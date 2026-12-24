//! Local control IPC (AF_UNIX socket on Unix; user-private named pipe on Windows).

#[cfg(unix)]
use std::io::{self, BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
use crate::config::control_socket_path;

#[cfg(unix)]
pub fn bind_ipc_listener() -> io::Result<UnixListener> {
    let path = control_socket_path();
    if UnixStream::connect(&path).is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AddrInUse,
            "Retype is already running",
        ));
    }
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path)?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    listener.set_nonblocking(true)?;
    Ok(listener)
}

#[cfg(unix)]
pub fn read_request(stream: &mut UnixStream) -> io::Result<String> {
    let mut request = String::new();
    BufReader::new(stream.take(4096)).read_line(&mut request)?;
    Ok(request)
}

#[cfg(unix)]
pub fn send_ipc(cmd: &str) -> Option<serde_json::Value> {
    let path = control_socket_path();
    let mut stream = UnixStream::connect(path).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    stream.write_all(format!("{cmd}\n").as_bytes()).ok()?;
    let mut buf = String::new();
    stream.read_to_string(&mut buf).ok()?;
    serde_json::from_str(buf.trim()).ok()
}

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::fs::{File, OpenOptions};
    #[cfg(not(test))]
    use std::hash::{Hash, Hasher};
    use std::io::{self, BufRead, BufReader, Read, Write};
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use std::ptr;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::time::{Duration, Instant};

    const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;
    const ERROR_PIPE_BUSY: u32 = 231;
    const ERROR_PIPE_CONNECTED: u32 = 535;
    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
    const PIPE_REJECT_REMOTE_CLIENTS: u32 = 0x0000_0008;
    const SECURITY_ANONYMOUS: u32 = 0x0000_0000;

    #[repr(C)]
    struct SECURITY_ATTRIBUTES {
        n_length: u32,
        lp_security_descriptor: *mut c_void,
        b_inherit_handle: i32,
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            string_security_descriptor: *const u16,
            string_sd_revision: u32,
            security_descriptor: *mut *mut c_void,
            security_descriptor_size: *mut u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLastError() -> u32;
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
        fn CreateNamedPipeW(
            lp_name: *const u16,
            dw_open_mode: u32,
            dw_pipe_mode: u32,
            n_max_instances: u32,
            n_out_buffer_size: u32,
            n_in_buffer_size: u32,
            n_default_time_out: u32,
            lp_security_attributes: *const SECURITY_ATTRIBUTES,
        ) -> *mut c_void;
        fn ConnectNamedPipe(h_named_pipe: *mut c_void, lp_overlapped: *mut c_void) -> i32;
        fn DisconnectNamedPipe(h_named_pipe: *mut c_void) -> i32;
        fn FlushFileBuffers(h_file: *mut c_void) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    fn pipe_name() -> String {
        #[cfg(test)]
        return format!(r"\\.\pipe\retype-test-{}", std::process::id());
        #[cfg(not(test))]
        {
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            std::env::var_os("USERDOMAIN").hash(&mut hash);
            std::env::var_os("USERNAME").hash(&mut hash);
            format!(r"\\.\pipe\retype-{:016x}", hash.finish())
        }
    }

    fn create_pipe() -> io::Result<File> {
        unsafe {
            let mut descriptor = ptr::null_mut();
            // Only the pipe owner and LocalSystem may open this endpoint.
            if ConvertStringSecurityDescriptorToSecurityDescriptorW(
                wide("D:P(A;;GA;;;OW)(A;;GA;;;SY)").as_ptr(),
                1,
                &mut descriptor,
                ptr::null_mut(),
            ) == 0
            {
                return Err(io::Error::last_os_error());
            }
            let security = SECURITY_ATTRIBUTES {
                n_length: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
                lp_security_descriptor: descriptor,
                b_inherit_handle: 0,
            };
            // Duplex, first instance, byte mode, blocking, reject remote clients.
            let handle = CreateNamedPipeW(
                wide(&pipe_name()).as_ptr(),
                PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
                PIPE_REJECT_REMOTE_CLIENTS,
                1,
                65536,
                4096,
                0,
                &security,
            );
            let error = io::Error::last_os_error();
            LocalFree(descriptor);
            if handle == INVALID_HANDLE_VALUE {
                return Err(error);
            }
            Ok(File::from_raw_handle(handle))
        }
    }

    pub struct Request {
        pub command: String,
        pub reply: Sender<serde_json::Value>,
    }

    pub fn listen() -> io::Result<Receiver<Request>> {
        let first = create_pipe()?;
        let (tx, rx) = mpsc::channel::<Request>();
        std::thread::Builder::new()
            .name("retype-ipc".into())
            .spawn(move || {
                let mut pipe = first;
                loop {
                    let connected = unsafe {
                        ConnectNamedPipe(pipe.as_raw_handle(), ptr::null_mut()) != 0
                            || GetLastError() == ERROR_PIPE_CONNECTED
                    };
                    if connected {
                        let mut line = String::new();
                        if BufReader::new((&mut pipe).take(4096))
                            .read_line(&mut line)
                            .is_ok()
                            && !line.is_empty()
                        {
                            let (reply, response) = mpsc::channel();
                            if tx
                                .send(Request {
                                    command: line,
                                    reply,
                                })
                                .is_err()
                            {
                                break;
                            }
                            if let Ok(value) = response.recv_timeout(Duration::from_secs(3)) {
                                if writeln!(pipe, "{value}").is_ok() {
                                    unsafe {
                                        FlushFileBuffers(pipe.as_raw_handle());
                                    }
                                }
                            }
                        }
                    }
                    unsafe {
                        DisconnectNamedPipe(pipe.as_raw_handle());
                    }
                }
            })?;
        Ok(rx)
    }

    pub fn send(cmd: &str) -> Option<serde_json::Value> {
        let name = pipe_name();
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut pipe = loop {
            match OpenOptions::new()
                .read(true)
                .write(true)
                .security_qos_flags(SECURITY_ANONYMOUS)
                .open(&name)
            {
                Ok(pipe) => break pipe,
                Err(e)
                    if e.raw_os_error() == Some(ERROR_PIPE_BUSY as i32)
                        && Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Err(_) => return None,
            }
        };
        writeln!(pipe, "{cmd}").ok()?;
        let mut response = String::new();
        BufReader::new(pipe).read_line(&mut response).ok()?;
        serde_json::from_str(response.trim()).ok()
    }
}

#[cfg(windows)]
pub use windows::listen as bind_windows_listener;

#[cfg(windows)]
pub fn send_ipc(cmd: &str) -> Option<serde_json::Value> {
    windows::send(cmd)
}

#[cfg(not(any(unix, windows)))]
pub fn send_ipc(_cmd: &str) -> Option<serde_json::Value> {
    None
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn request_does_not_require_client_to_close_write_side() {
        let (mut client, mut server) = UnixStream::pair().unwrap();
        server
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        client.write_all(b"status\n").unwrap();
        assert_eq!(read_request(&mut server).unwrap(), "status\n");
    }
}

#[cfg(all(test, windows))]
#[test]
fn pipe_accepts_repeated_requests_and_large_replies() {
    let requests = bind_windows_listener().unwrap();
    let worker = std::thread::spawn(move || {
        for command in ["status", "pause", "status"] {
            let request = requests
                .recv_timeout(std::time::Duration::from_secs(3))
                .unwrap();
            assert_eq!(request.command.trim(), command);
            request
                .reply
                .send(serde_json::json!({"data": "a".repeat(70000)}))
                .unwrap();
        }
    });
    for command in ["status", "pause", "status"] {
        assert_eq!(
            send_ipc(command).unwrap()["data"].as_str().unwrap().len(),
            70000
        );
    }
    worker.join().unwrap();
}
