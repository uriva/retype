; Inno Setup script for Retype native Rust binary (per-user install, no UAC admin prompt required)
; Build with: iscc /DMyAppVersion=0.3.18 packaging\windows.iss
#ifndef MyAppVersion
  #define MyAppVersion "0.3.18"
#endif

#ifndef MyAppBinDir
  #define MyAppBinDir "..\target\release"
#endif

#define MyAppName "Retype"
#define MyAppPublisher "Uri Valevski"
#define MyAppURL "https://retype.uriv.me"
#define MyAppExeName "retype.exe"

[Setup]
AppId={{8F6C6E48-4C3B-4A84-9B0D-7C9C5F93D1B2}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL=https://github.com/uriva/retype/issues
AppUpdatesURL=https://github.com/uriva/retype/releases
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=Retype-Setup-v{#MyAppVersion}-windows-x64
SetupIconFile=..\build\icons\retype.ico
UninstallDisplayIcon={app}\retype.ico
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
AppMutex=Local\RetypeSingleInstanceMutex
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "autostart"; Description: "Start {#MyAppName} automatically when Windows starts"; GroupDescription: "Startup:"
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "Additional Icons:"; Flags: unchecked

[Files]
Source: "{#MyAppBinDir}\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\models\*"; DestDir: "{app}\models"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\build\icons\retype.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Parameters: "run"; IconFilename: "{app}\retype.ico"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Parameters: "run"; IconFilename: "{app}\retype.ico"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "Retype"; ValueData: """{app}\{#MyAppExeName}"" run"; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#MyAppExeName}"; Parameters: "run"; Description: "Launch {#MyAppName} now (runs in the system tray)"; Flags: nowait postinstall skipifsilent runhidden
