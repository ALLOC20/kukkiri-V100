#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef Runtime
  #define Runtime ""
#endif

[Setup]
AppId={{6F1C8E2A-3B7D-4C1E-9A55-0D4E2B7C9F10}
AppName=kukkiri
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\kukkiri
UsePreviousAppDir=yes
DisableDirPage=auto
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
Uninstallable=no
CreateUninstallRegKey=no
UpdateUninstallLogAppName=no
OutputDir=..\..\dist
OutputBaseFilename=kukkiri-update-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=kukkiri.ico
WizardStyle=modern

[InstallDelete]
Type: filesandordirs; Name: "{app}\Lib\site-packages\kukkiri.new"
Type: filesandordirs; Name: "{app}\Lib\site-packages\kukkiri.old"
Type: files; Name: "{app}\Lib\site-packages\kukkiri-update.json"
Type: filesandordirs; Name: "{app}\Lib\site-packages\kukkiri-*.dist-info.new"

[Files]
Source: "..\..\dist\update\kukkiri\*"; DestDir: "{app}\Lib\site-packages\kukkiri.new"; Flags: recursesubdirs ignoreversion

[Code]
function KukkiriRunning(): Boolean;
var
  Locator, Service, Procs: Variant;
  Path: String;
begin
  Result := True;  { if Windows cannot be asked, assume it is running: never swap files under a running restore }
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\CIMV2');
    Path := ExpandConstant('{app}');
    StringChangeEx(Path, '\', '\\', True);
    Procs := Service.ExecQuery('SELECT ProcessId FROM Win32_Process WHERE ExecutablePath LIKE ''' + Path + '\\python%''');
    Result := Procs.Count > 0;
  except
    Result := True;
  end;
end;

function InstalledRuntime(): String;
var
  S: AnsiString;
begin
  Result := '';
  if LoadStringFromFile(ExpandConstant('{app}\runtime.txt'), S) then
    Result := Trim(String(S));
end;

function InstalledDir(): String;
var
  Key: String;
begin
  { where the full installer put kukkiri (its uninstall entry, per user or for all users); empty when not installed }
  Key := 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{6F1C8E2A-3B7D-4C1E-9A55-0D4E2B7C9F10}_is1';
  Result := '';
  if not RegQueryStringValue(HKCU, Key, 'InstallLocation', Result) then
    RegQueryStringValue(HKLM, Key, 'InstallLocation', Result);
end;

function InitializeSetup(): Boolean;
var
  Dir: String;
begin
  { before any page: without an installed kukkiri there is nothing to update, so say where the full installer is }
  Dir := InstalledDir();
  Result := (Dir <> '') and FileExists(AddBackslash(Dir) + 'python.exe');
  if not Result then
    SuppressibleMsgBox('This small installer updates an existing kukkiri installation, and kukkiri is not installed on this PC.' + #13#10#13#10 +
      'Download the full installer from huggingface.co/treehog/kukkiri (folder windows), or use the ' +
      'download link in kukkiri''s README.', mbInformation, MB_OK, IDOK);  { silent runs (/SUPPRESSMSGBOXES) do not wait }
end;

function UpdateInFlight(): Boolean;
var
  S: AnsiString;
begin
  { the launcher is mid-swap or mid-rollback (kukkiri.old may be the only good copy): it finishes or undoes that at its
    next start, so nothing is touched here before then }
  Result := not DirExists(ExpandConstant('{app}\Lib\site-packages\kukkiri'));
  if LoadStringFromFile(ExpandConstant('{app}\Lib\site-packages\kukkiri-update.json'), S) then
    Result := Result or (Pos('"swapping"', String(S)) > 0) or (Pos('"rolling_back"', String(S)) > 0);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not FileExists(ExpandConstant('{app}\python.exe')) then
    Result := 'kukkiri is not installed in ' + ExpandConstant('{app}') + '. Install kukkiri with the full installer first.'
  else if ('{#Runtime}' <> '') and (InstalledRuntime() <> '{#Runtime}') then
    Result := 'kukkiri {#AppVersion} needs different program components (Python, PyTorch, CUDA) than the kukkiri ' +
      'installed in ' + ExpandConstant('{app}') + ', so this small installer can''t update it. Use the full installer ' +
      'of kukkiri {#AppVersion} instead: huggingface.co/treehog/kukkiri, folder windows.'
  else if UpdateInFlight() then
    Result := 'An earlier kukkiri update did not finish. Start kukkiri once (it finishes or undoes that update), close ' +
      'it, and run this installer again.'
  else if KukkiriRunning() then
    Result := 'kukkiri is running (or Windows could not tell). Close it, stopping any restore, and run the update again.';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Pkg, NewPkg, OldPkg: String;
begin
  if CurStep = ssPostInstall then begin
    Pkg := ExpandConstant('{app}\Lib\site-packages\kukkiri');
    NewPkg := Pkg + '.new';
    OldPkg := Pkg + '.old';
    if KukkiriRunning() then  { started while the update was unpacking }
      RaiseException('kukkiri was started during the update; nothing was changed. Close it and run the update again.');
    if not RenameFile(Pkg, OldPkg) then
      RaiseException('Could not move the installed kukkiri aside; nothing was changed.');
    if not RenameFile(NewPkg, Pkg) then begin
      RenameFile(OldPkg, Pkg);
      RaiseException('Could not put the new kukkiri in place; the installed one was kept.');
    end;
    DelTree(OldPkg, True, True, True);
  end;
end;
