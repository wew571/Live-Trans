#define AppName "Live Trans"
#define AppRepository "https://github.com/wew571/Live-Trans"

[Setup]
AppId={{16DD6EC7-F4B3-4195-8966-B2C50E796C5D}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Live Trans
AppPublisherURL={#AppRepository}
AppSupportURL={#AppRepository}/issues
AppUpdatesURL={#AppRepository}/releases
VersionInfoVersion={#AppVersion}
VersionInfoDescription=Live Trans Windows Setup
VersionInfoProductTextVersion={#AppCommit}
DefaultDirName={localappdata}\Programs\Live Trans
DisableDirPage=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.19041
UninstallDisplayIcon={app}\frontend\assets\live-trans.ico
SetupIconFile=..\frontend\assets\live-trans.ico
OutputBaseFilename=Live-Trans-Setup-v{#AppVersion}-win-x64
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
Type: filesandordirs; Name: "{app}\core"; Check: IsExistingLiveTransInstall
Type: filesandordirs; Name: "{app}\frontend"; Check: IsExistingLiveTransInstall

[Files]
Source: "app-version.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\main.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\requirements*.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\core\*"; DestDir: "{app}\core"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\frontend\*"; DestDir: "{app}\frontend"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\third_party\*"; DestDir: "{app}\third_party"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#RuntimeDir}\*"; DestDir: "{app}\runtime\python"; Excludes: "*.pdb"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Live Trans"; Filename: "{app}\runtime\python\pythonw.exe"; Parameters: "-E -s ""{app}\main.py"""; WorkingDir: "{app}"; IconFilename: "{app}\frontend\assets\live-trans.ico"
Name: "{autodesktop}\Live Trans"; Filename: "{app}\runtime\python\pythonw.exe"; Parameters: "-E -s ""{app}\main.py"""; WorkingDir: "{app}"; IconFilename: "{app}\frontend\assets\live-trans.ico"; Tasks: desktopicon
Name: "{autoprograms}\Uninstall Live Trans"; Filename: "{uninstallexe}"

[Run]
Filename: "{app}\runtime\python\pythonw.exe"; Parameters: "-E -s ""{app}\main.py"""; WorkingDir: "{app}"; Description: "Open Live Trans"; Flags: nowait postinstall skipifsilent

[Code]
function IsExistingLiveTransInstall: Boolean;
begin
  Result := FileExists(ExpandConstant('{app}\main.py')) and
            (FileExists(ExpandConstant('{app}\app-version.txt')) or
             (FileExists(ExpandConstant('{app}\requirements-live.txt')) and
              FileExists(ExpandConstant('{app}\runtime\python\pythonw.exe'))));
end;
