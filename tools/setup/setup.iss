; Inno Setup recipe. Run through tools/setup/build.py, which passes Version, Source and Output.
[Setup]
AppId={{6B0C6E0B-6B0D-4E0C-9C55-9B7E1E0F5A21}
AppName=Boss Farm
AppVersion={#Version}
AppVerName=Boss Farm {#Version}
AppPublisher=Boss Farm
DefaultDirName={localappdata}\Programs\Boss Farm
DefaultGroupName=Boss Farm
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputDir={#Output}
OutputBaseFilename=Boss Farm Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\Boss Farm.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Put an icon on the desktop"

[InstallDelete]
; files of an older version; settings are in another folder
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#Source}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\Boss Farm"; Filename: "{app}\Boss Farm.exe"
Name: "{group}\Boss Farm guide"; Filename: "{app}\Guide.txt"
Name: "{group}\Uninstall Boss Farm"; Filename: "{uninstallexe}"
Name: "{userdesktop}\Boss Farm"; Filename: "{app}\Boss Farm.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Guide.txt"; Description: "Read the short guide"; Flags: postinstall shellexec skipifsilent
Filename: "{app}\Boss Farm.exe"; Description: "Start Boss Farm"; Flags: postinstall nowait skipifsilent

[Code]
procedure CurUninstallStepChanged(Step: TUninstallStep);
begin
  if (Step = usPostUninstall) and not UninstallSilent and DirExists(ExpandConstant('{localappdata}\BossFarm')) then
    if MsgBox('Also delete your Boss Farm settings, Discord link and logs?', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(ExpandConstant('{localappdata}\BossFarm'), True, True, True);
end;
