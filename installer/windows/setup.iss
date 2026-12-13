; Inno Setup 6 Script for LSV Chassis Studio (Windows x64 Installer)
#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif

[Setup]
AppId={{8D4F6E2A-7B19-4C3E-9A51-2F8C60E1D4B8}
AppName=LSV Chassis Studio (低速车底盘多架构寻优试验台)
AppVersion={#MyAppVersion}
AppPublisher=Jiaqi Wu
DefaultDirName={autopf}\LSV-Chassis-Studio
DefaultGroupName=LSV Chassis Studio
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\..\dist
OutputBaseFilename=LSV-Chassis-Studio-Setup-v{#MyAppVersion}-win64
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut (创建桌面快捷方式)"; GroupDescription: "Additional icons:"

[Files]
Source: "..\..\dist\LSV-Chassis-Studio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\LSV Chassis Studio (实时动力学服务版)"; Filename: "{app}\LSV-Chassis-Studio.exe"
Name: "{group}\LSV Chassis Studio (离线单页免服务版)"; Filename: "{app}\Studio-Offline.html"
Name: "{group}\Uninstall LSV Chassis Studio"; Filename: "{uninstallexe}"
Name: "{autodesktop}\LSV Chassis Studio 底盘寻优工作台"; Filename: "{app}\LSV-Chassis-Studio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\LSV-Chassis-Studio.exe"; Description: "Launch LSV Chassis Studio now (立即启动底盘寻优试验台)"; Flags: nowait postinstall skipifsilent
