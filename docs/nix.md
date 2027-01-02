# Retype with Nix

The flake supports Linux (x86_64 and ARM64) and macOS (Apple Silicon).
With flakes enabled, install the CLI and bundled models in your profile:

```bash
nix profile install github:uriva/retype
retype run
```

The package leaves device permissions and autostart unchanged.
On Linux, grant access to input devices and `/dev/uinput` using the udev rules in [install.sh](../install.sh).
On macOS, grant Accessibility permission when prompted.

## Build from source

With flakes enabled, run these commands from the repository root:

```bash
nix build                       # Build and test; writes ./result/bin/retype
nix run . -- test "akuo teh"    # Try offline correction
nix develop                     # Open a shell with Cargo, rustc, rustfmt and Clippy
```

To start the daemon in the foreground, run `nix run . -- run`.

## Declarative startup with nix-darwin or NixOS

Add this input to your system's `flake.nix`:

```nix
inputs.retype.url = "github:uriva/retype";
```

Bind the existing `outputs` arguments with `inputs@`, for example `outputs = inputs@{ self, nixpkgs, ... }: ...`.
Add the matching module below to the `modules` list in `darwinSystem` or `nixosSystem`.
Disable Retype's **Start at Login** before switching to avoid starting two copies.

### nix-darwin (Apple Silicon)

Start Retype at login for `system.primaryUser`:

```nix
({ pkgs, ... }:
let
  retype = inputs.retype.packages.${pkgs.stdenv.hostPlatform.system}.default;
in {
  environment.systemPackages = [ retype ];
  launchd.user.agents.retype.serviceConfig = {
    ProgramArguments = [ "${retype}/bin/retype" "run" ];
    RunAtLoad = true;
    KeepAlive.SuccessfulExit = false;
  };
})
```

Apply with `sudo darwin-rebuild switch --flake .`. Grant Retype Accessibility access in **System Settings → Privacy & Security**.
After an upgrade, macOS may ask again because the executable path changes.

### NixOS

Start Retype in each graphical session. The udev rules grant the active local user access to keyboards, mice, touchpads, and virtual input.

```nix
({ pkgs, ... }:
let
  retype = inputs.retype.packages.${pkgs.stdenv.hostPlatform.system}.default;
in {
  environment.systemPackages = [ retype ];
  boot.kernelModules = [ "uinput" ];
  services.udev.packages = [
    (pkgs.writeTextFile {
      name = "retype-udev-rules";
      destination = "/etc/udev/rules.d/70-retype.rules";
      text = ''
        SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", TAG+="uaccess"
        SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_MOUSE}=="1", TAG+="uaccess"
        SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_TOUCHPAD}=="1", TAG+="uaccess"
        SUBSYSTEM=="misc", KERNEL=="uinput", TAG+="uaccess"
      '';
    })
  ];
  systemd.user.services.retype = {
    description = "Retype keyboard layout switching and autocorrect";
    wantedBy = [ "graphical-session.target" ];
    partOf = [ "graphical-session.target" ];
    path = [ pkgs.glib "/run/current-system/sw" ]; # gdbus, gsettings and desktop tools
    serviceConfig = {
      ExecStart = "${retype}/bin/retype run";
      Restart = "on-failure";
      RestartSec = 2;
      MemorySwapMax = 0;
    };
  };
})
```

Apply with `sudo nixos-rebuild switch --flake .`. Reboot once to apply the rules to existing devices.

## Check the daemon

Run `retype status` after login to check the daemon.
