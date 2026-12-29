; Inno Setup script of the TorqueForge 3D installer – run through packaging/build.ps1, which stages
;   build\stage\app                    the program (TorqueForge3D.exe + runtime)
;   build\stage\licenses               license texts of TorqueForge and its Python runtime / libraries
;   build\stage\LICENSE.txt, LICENSE_AND_DISCLAIMER(_DE).txt, THIRD_PARTY_NOTICES.txt   (UTF-8 with BOM)
;   build\stage\femm-installer         the original, unmodified FEMM 5 installer (signed by D. Meeker)
;   build\stage\wheels                 full edition: the wheels for Python / MATLAB scripting (/DWheels)
; and passes /DAppVersion=x.y.z, /DFemmSetupName=<file name of the FEMM installer> (without it, build.ps1 -NoFemm:
; no FEMM installer in the setup and no page for it), /DStage=<stage folder> and
; /DAppPublisher=<licensor named in LICENSE>, /DAppURL=<its web site> (packaging/product.py).
; Demo edition (build.ps1 -Edition demo): /DDemo /DDemoExpires=yyyymmdd – a separate product "TorqueForge 3D Demo"
; (own AppId, folder and uninstaller, no file association) whose setup refuses to run after the expiry date.
;
; FEMM 5 is optional (TorqueForge has its own 2D solver, which needs a processor with AVX2). Two separate
; installations: step 1 runs the original FEMM installer (its own wizard, license pages and uninstaller) if the user
; ticks it and FEMM 5 is not installed yet; step 2 installs TorqueForge, which only finds FEMM and runs it as a
; separate process. Uninstalling TorqueForge leaves FEMM untouched. Silent installs never run the FEMM installer.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef AppPublisher
  #error AppPublisher not defined – build through packaging\build.ps1 (the licensor named in LICENSE)
#endif
#ifndef AppURL
  #error AppURL not defined – build through packaging\build.ps1
#endif
#define BaseName "TorqueForge 3D"
#define AppExe "TorqueForge3D.exe"
#define FilePrefix "TorqueForge3D-"
#define ProgId "TorqueForge3D.Project"
; AppIds identify the products for upgrades and uninstall – never change them, and never use one twice. Used by the
; former setups with the 2D part alone, not to be used again: 0ED73BAF-1BB0-4F90-BE8E-C7E8C920921E (TorqueForge),
; 025B2A79-73BA-4112-B4F2-80295939ECF6 (its demo).
#ifdef Demo
  #ifndef DemoExpires
    #error DemoExpires not defined – build through packaging\build.ps1 -Edition demo
  #endif
  #define AppName BaseName + " Demo"
  #define AppIdGuid "{{0C95BB31-5C28-49DA-B82D-47CBD8AD56E7}"
  #define OutName FilePrefix + AppVersion + "-demo_limited_time-Setup"
#else
  #define AppName BaseName
  #define AppIdGuid "{{62E8DA88-B1D3-4B8B-A102-C1D3FD3680B2}"
  #define OutName FilePrefix + AppVersion + "-Setup"
#endif
#ifndef Stage
  #define Stage "build\stage"
#endif
#define FemmKey "SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\FEMM_is1"

[Setup]
AppId={#AppIdGuid}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}
VersionInfoVersion={#AppVersion}
VersionInfoCompany={#AppPublisher}
VersionInfoCopyright=© {#AppPublisher}
VersionInfoProductName={#AppName}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; per-machine install by default, the user may pick a per-user install (no admin rights needed)
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
; license of TorqueForge, PolyForm Strict, and the disclaimer (must be accepted to install)
LicenseFile={#Stage}\LICENSE_AND_DISCLAIMER.txt
InfoBeforeFile={#Stage}\THIRD_PARTY_NOTICES.txt
OutputDir=build\installer
OutputBaseFilename={#OutName}
SetupIconFile=..\torqueforge\gui\resources\torqueforge.ico
UninstallDisplayIcon={app}\{#AppExe}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesAssociations=yes
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "german"; MessagesFile: "compiler:Languages\German.isl"; LicenseFile: "{#Stage}\LICENSE_AND_DISCLAIMER_DE.txt"

[CustomMessages]
english.FemmCaption=Step 1 of 2: FEMM 5 (optional)
english.FemmDescription=An alternative 2D field solver, a separate program with its own license.
english.FemmIntro=TorqueForge has its own 2D field solver and does not need FEMM. FEMM 5 (Finite Element Method Magnetics) by David Meeker can be chosen as the 2D field solver instead. It is an independent program: it is not covered by the TorqueForge license and has its own installer, its own license terms (MIT, field solvers GPL v3) and its own uninstaller. Website: https://www.femm.info
english.FemmMissing=FEMM 5 was not found on this computer. If you tick the box below, the original FEMM 5 installer starts when you click Next. Please read and accept the FEMM license there. You can also install FEMM later.
english.FemmFound=FEMM 5 is already installed:%n%1%n%nTorqueForge can use this installation. Click Next to continue with step 2, the installation of TorqueForge.
english.FemmStillMissing=FEMM 5 was not installed.%n%nClick Next to continue without FEMM, or tick the box to start the FEMM installer again.
english.FemmNoAvx2=The built-in 2D solver of TorqueForge needs a processor with AVX2, which was not detected on this computer. Without FEMM 5, TorqueForge cannot solve 2D models here.
english.FemmInstall=Install FEMM 5 as well
english.FemmRunFailed=The FEMM installer could not be started: %1
english.AssocTask=Open TorqueForge projects (*.tqf) with {#BaseName}
english.AssocGroup=File association:
english.FemmWebsite=FEMM website
english.ThirdParty=Third-party licenses
english.Scripting=Python and MATLAB scripting (wheels)
german.FemmCaption=Schritt 1 von 2: FEMM 5 (optional)
german.FemmDescription=Ein alternativer 2D-Feldlöser, ein eigenständiges Programm mit eigener Lizenz.
german.FemmIntro=TorqueForge hat einen eigenen 2D-Feldlöser und braucht FEMM nicht. FEMM 5 (Finite Element Method Magnetics) von David Meeker kann stattdessen als 2D-Feldlöser gewählt werden. Es ist ein unabhängiges Programm: Es fällt nicht unter die TorqueForge-Lizenz und hat einen eigenen Installer, eigene Lizenzbedingungen (MIT, Feldlöser GPL v3) und eine eigene Deinstallation. Website: https://www.femm.info
german.FemmMissing=FEMM 5 wurde auf diesem Computer nicht gefunden. Wenn Sie unten das Kästchen ankreuzen, startet mit „Weiter“ der originale FEMM-5-Installer. Bitte lesen und akzeptieren Sie dort die FEMM-Lizenz. Sie können FEMM auch später installieren.
german.FemmFound=FEMM 5 ist bereits installiert:%n%1%n%nTorqueForge kann diese Installation verwenden. Mit „Weiter“ geht es zu Schritt 2, der Installation von TorqueForge.
german.FemmStillMissing=FEMM 5 wurde nicht installiert.%n%nMit „Weiter“ fahren Sie ohne FEMM fort. Kreuzen Sie das Kästchen an, um den FEMM-Installer erneut zu starten.
german.FemmNoAvx2=Der eingebaute 2D-Löser von TorqueForge braucht einen Prozessor mit AVX2, der auf diesem Computer nicht erkannt wurde. Ohne FEMM 5 kann TorqueForge hier keine 2D-Modelle lösen.
german.FemmInstall=FEMM 5 zusätzlich installieren
german.FemmRunFailed=Der FEMM-Installer konnte nicht gestartet werden: %1
german.AssocTask=TorqueForge-Projekte (*.tqf) mit {#BaseName} öffnen
german.AssocGroup=Dateizuordnung:
german.FemmWebsite=FEMM-Website
german.ThirdParty=Lizenzen von Drittanbietern
german.Scripting=Skripte aus Python und MATLAB (Wheels)

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
#ifndef Demo
Name: "assoc"; Description: "{cm:AssocTask}"; GroupDescription: "{cm:AssocGroup}"
#endif

[Files]
#ifdef FemmSetupName
; the original FEMM installer – only extracted to a temporary folder and run in step 1, never installed by us
Source: "{#Stage}\femm-installer\{#FemmSetupName}"; Flags: dontcopy
#endif
Source: "{#Stage}\app\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Stage}\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Stage}\THIRD_PARTY_NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion
#ifdef Wheels
; full edition: TorqueForge as Python packages for scripting from an own Python / MATLAB (wheels\INSTALL.txt)
Source: "{#Stage}\wheels\*"; DestDir: "{app}\wheels"; Flags: ignoreversion
#endif

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\{cm:ThirdParty}"; Filename: "{app}\THIRD_PARTY_NOTICES.txt"
Name: "{group}\{cm:FemmWebsite}"; Filename: "https://www.femm.info"
#ifdef Wheels
Name: "{group}\{cm:Scripting}"; Filename: "{app}\wheels\INSTALL.txt"
#endif
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Registry]
#ifndef Demo
; the default program of .tqf is removed on uninstall only while it is still this product ([Code]).
Root: HKA; Subkey: "Software\Classes\.tqf"; ValueType: string; ValueName: ""; ValueData: "{#ProgId}"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.tqf\OpenWithProgids"; ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\{#ProgId}"; ValueType: string; ValueName: ""; ValueData: "{#BaseName} project"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\{#ProgId}\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#AppExe},0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\{#ProgId}\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExe}"" ""%1"""; Tasks: assoc

#endif
[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[Code]
#ifdef Demo
{ The demo setup does not run after the last day of the demo period. }
function InitializeSetup(): Boolean;
begin
  Result := GetDateTimeString('yyyymmdd', #0, #0) <= '{#DemoExpires}';
  if not Result then
    MsgBox('The demo period of TorqueForge has ended. Full licenses are not available yet. If you are interested, write to licence@torqueforge.de.', mbError, MB_OK);
end;

#else
{ .tqf: remove the default program only if it is still this product (another program may have taken it over). }
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Prog: String;
begin
  if CurUninstallStep = usUninstall then
    if RegQueryStringValue(HKA, 'Software\Classes\.tqf', '', Prog) and (Prog = '{#ProgId}') then
      RegDeleteValue(HKA, 'Software\Classes\.tqf', '');
end;

#endif
#ifdef FemmSetupName
var
  FemmPage: TOutputMsgWizardPage;
  FemmCheck: TNewCheckBox;

function IsProcessorFeaturePresent(Feature: DWORD): BOOL;
  external 'IsProcessorFeaturePresent@kernel32.dll stdcall';

{ The built-in 2D solver runs on this computer (as torqueforge.femm.own.native): 40 = AVX2. }
function OwnSolverRuns(): Boolean;
begin
  Result := IsProcessorFeaturePresent(40);
end;

{ Installation folder of FEMM 5 registered by its own installer ('' if none), FEMM executable present. }
function FemmDir(): String;
var
  Loc: String;
begin
  Result := '';
  if not RegQueryStringValue(HKLM32, '{#FemmKey}', 'InstallLocation', Loc) then
    if not RegQueryStringValue(HKLM64, '{#FemmKey}', 'InstallLocation', Loc) then
      if not RegQueryStringValue(HKCU, '{#FemmKey}', 'InstallLocation', Loc) then
        Loc := '';
  if (Loc <> '') and FileExists(AddBackslash(Loc) + 'bin\femm_headlessw.exe') then
    Result := Loc;
end;

{ Text and check box of step 1; Missing: the message while FEMM is not installed. }
procedure UpdateFemmPage(Missing: String);
var
  Dir, Text: String;
begin
  Dir := FemmDir();
  Text := CustomMessage('FemmIntro') + #13#10#13#10;
  if Dir <> '' then
    Text := Text + FmtMessage(CustomMessage('FemmFound'), [Dir])
  else
  begin
    if not OwnSolverRuns() then
      Text := Text + CustomMessage('FemmNoAvx2') + #13#10#13#10;
    Text := Text + CustomMessage(Missing);
  end;
  FemmPage.MsgLabel.Caption := Text;
  FemmPage.MsgLabel.AdjustHeight();  { the label keeps the height of its first text otherwise }
  FemmCheck.Visible := Dir = '';
end;

procedure InitializeWizard();
begin
  { step 1 comes first, right after the welcome page – before the TorqueForge license }
  FemmPage := CreateOutputMsgPage(wpWelcome, CustomMessage('FemmCaption'), CustomMessage('FemmDescription'), '');
  FemmCheck := TNewCheckBox.Create(FemmPage);
  FemmCheck.Parent := FemmPage.Surface;
  FemmCheck.Caption := CustomMessage('FemmInstall');
  FemmCheck.Width := FemmPage.SurfaceWidth;
  FemmCheck.Height := ScaleY(17);
  FemmCheck.Top := FemmPage.SurfaceHeight - FemmCheck.Height;
  FemmCheck.Anchors := [akLeft, akRight, akBottom];
  { ticked only where the built-in solver does not run }
  FemmCheck.Checked := not OwnSolverRuns();
  UpdateFemmPage('FemmMissing');
end;

{ Runs the original FEMM installer with its own wizard (no silent switches), waits for it to finish. }
procedure RunFemmInstaller();
var
  Rc: Integer;
begin
  ExtractTemporaryFile('{#FemmSetupName}');
  if not Exec(ExpandConstant('{tmp}\{#FemmSetupName}'), '', '', SW_SHOW, ewWaitUntilTerminated, Rc) then
    MsgBox(FmtMessage(CustomMessage('FemmRunFailed'), [SysErrorMessage(Rc)]), mbError, MB_OK);
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  { also called in silent installs, which never run the FEMM installer }
  if (CurPageID = FemmPage.ID) and FemmCheck.Checked and (FemmDir() = '') and not WizardSilent() then
  begin
    WizardForm.Hide();
    try
      RunFemmInstaller();
    finally
      WizardForm.Show();
    end;
    { cancelled or failed: stay on the page, the next click goes on without FEMM }
    Result := FemmDir() <> '';
    FemmCheck.Checked := False;
    UpdateFemmPage('FemmStillMissing');
  end;
end;
#endif
