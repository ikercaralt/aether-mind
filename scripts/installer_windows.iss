[Setup]
AppName=AETHER-MIND
AppVersion=1.0.0
AppPublisher=Iker Caralt Amaro
DefaultDirName={localappdata}\Programs\AETHER-MIND
DefaultGroupName=AETHER-MIND
OutputDir=..\dist\installer
OutputBaseFilename=AETHER-MIND-Setup
SetupIconFile=..\assets\aether_icon.ico
Compression=lzma2
SolidCompression=yes
PrivilegesRequired=lowest

[Files]
Source: "..\dist\AETHER-MIND\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\AETHER-MIND"; Filename: "{app}\AETHER-MIND.exe"
Name: "{userdesktop}\AETHER-MIND"; Filename: "{app}\AETHER-MIND.exe"

[Run]
Filename: "{app}\AETHER-MIND.exe"; Description: "Ejecutar AETHER-MIND"; Flags: nowait postinstall skipifsilent
