@echo off
setlocal DisableDelayedExpansion

REM ======================================================================
REM vloopmap-menu.bat - every setting of vloopmap on one screen.
REM Double-click it, or drop a folder of photos, videos or a list on it.
REM It only puts a command line together, shows it, and runs it: what a value
REM may be is for vloopmap to say. Nothing is needed beside vloopmap.exe.
REM ======================================================================

REM The inputs and the exe are found before delayed expansion is on, which would eat
REM a '!' in their names. After that every path is written !SO!, never %SO%: a ')' in
REM one ("scene (2)") would close the block it stands in.
set "ROOT=%~dp0"
set "SAVED=%~dp0vloopmap-menu.cfg"
set "N_IN=0"
:take
if "%~1"=="" goto taken
set /a N_IN+=1
set "IN_%N_IN%=%~f1"
shift /1
goto take
:taken
set "EXE="
for %%P in ("%ROOT%vloopmap.exe" "%ROOT%target\release\vloopmap.exe") do if not defined EXE if exist "%%~fP" set "EXE=%%~fP"
if not defined EXE for %%P in (vloopmap.exe) do set "EXE=%%~$PATH:P"
if defined EXE for %%P in ("%EXE%") do set "CFGFILE=%%~dpPvloopmap.cfg"
setlocal EnableDelayedExpansion

if not defined EXE (
    echo vloopmap.exe is not beside this file, in target\release, or on PATH.
    set /p "K=Enter to close: "
    exit /b 1
)
for /l %%i in (1,1,!N_IN!) do if "!IN_%%i:~-1!"=="\" if not "!IN_%%i:~-2,1!"==":" set "IN_%%i=!IN_%%i:~0,-1!"

REM Colours, unless NO_COLOR is set.
set "E="
if not defined NO_COLOR for /f %%a in ('echo prompt $E^| "%ComSpec%" /d /q') do set "E=%%a"
set "C_SET=" & set "C_DIM=" & set "C_TOP=" & set "C_END="
if defined E set "C_SET=!E![93m" & set "C_DIM=!E![90m" & set "C_TOP=!E![96m" & set "C_END=!E![0m"

set "NAMES=FOLD SIZE PASSES FIXED CUTOFF MINUTES CONF FORMATS REFINE KEEP BACKEND VRAM SKY PPISP PEOPLE MARGIN SURE FRAMES MOVE THIN FISHEYE PANO STRETCH EXTRA"
for %%n in (%NAMES%) do set "S_%%n="
if exist "!SAVED!" for /f "usebackq eol=# tokens=1* delims==" %%a in ("!SAVED!") do for %%n in (%NAMES%) do if "%%a"=="%%n" set "S_%%n=%%b"

REM What vloopmap's own settings file sets still holds where this menu says auto.
set "CFG="
if exist "!CFGFILE!" for /f "usebackq eol=# tokens=1 delims== " %%a in ("!CFGFILE!") do set "CFG=!CFG! %%a"

set "OUT="
set "LAST="
set "NOTE="
set /a EMPTY=0
call :count

REM ---------------------------------------------------------------- screen
:menu
call :command
cls
echo !C_TOP! vloopmap menu!C_END!   photos in, point cloud and camera poses out
echo  ----------------------------------------------------------------------------
if !N_IN! equ 0 echo   I  Input    !C_SET!none yet: type I, or drop a folder on this file!C_END!
for /l %%i in (1,1,!N_IN!) do echo   I  Input    !IN_%%i!
if defined COUNT echo              !C_DIM!!COUNT! photos!C_END!
if defined OUT echo   O  Output   !OUT!
if not defined OUT echo   O  Output   !C_DIM!auto: beside the input, ending in _out_loopmap!C_END!
echo  ----------------------------------------------------------------------------
call :row  1 "Photos used"      FOLD    auto    13 "Leave out sky"     SKY     auto
call :row  2 "Working size px"  SIZE    auto    14 "Even exposure"     PPISP   auto
call :row  3 "Most passes"      PASSES  32      15 "Leave out people"  PEOPLE  no
call :row  4 "Never stop early" FIXED   no      16 "People margin %%"  MARGIN  2
call :row  5 "Settled below"    CUTOFF  0.2     17 "People sureness"   SURE    0.08
call :row  6 "Time limit min"   MINUTES 30      18 "Video frames"      FRAMES  auto
call :row  7 "Points dropped"   CONF    0.03    19 "Video step"        MOVE    auto
call :row  8 "Exports"          FORMATS all     20 "Thin slow video"   THIN    yes
call :row  9 "Refine cameras"   REFINE  yes     21 "Fisheye degrees"   FISHEYE auto
call :row 10 "Keep prep folder" KEEP    no      22 "Find panoramas"    PANO    yes
call :row 11 "Backend"          BACKEND auto    23 "Squeeze odd shapes" STRETCH no
call :row 12 "Video memory MiB" VRAM    auto    24 "Extra options"     EXTRA   none
echo  ----------------------------------------------------------------------------
if defined CFG echo   !C_DIM!vloopmap.cfg also sets:!CFG! ^(used where nothing is set here^)!C_END!
echo   !C_DIM!vloopmap!INPUTS!!ARGS!!C_END!
echo.
echo   P plan, run nothing     R run          S save settings    D back to defaults
echo   A add another input     E open output  H vloopmap's help  Q quit
if defined NOTE echo.
if defined NOTE echo   !C_SET!!NOTE!!C_END!
set "NOTE="
echo.
set "K="
set /p "K=  A number or a letter, then Enter: "
REM Nobody at the keyboard (the input ran out): do not draw this for ever.
if not defined K set /a EMPTY+=1
if !EMPTY! geq 20 exit /b 1
if not defined K goto menu
set /a EMPTY=0
set "K=!K: =!"
if not defined K goto menu
for %%k in (I O P R S D A E H Q) do if /i "!K!"=="%%k" goto do_%%k
for /l %%k in (1,1,24) do if "!K!"=="%%k" goto set_%%k
set "NOTE=Not one of the choices."
goto menu

REM ---------------------------------------------------------------- letters
:do_Q
exit /b 0

:do_I
set "ADD="
goto input
:do_A
set "ADD=1"
:input
echo.
echo   A folder of photos, a video, one photo, or a .txt list. Drag it here or paste it.
set "V="
set /p "V=  Input: "
if not defined V goto menu
set "V=!V:"=!"
if not defined V goto menu
call :fullpath
if not exist "!V!" set "NOTE=Not found: !V!" & goto menu
if not defined ADD for /l %%i in (1,1,!N_IN!) do set "IN_%%i="
if not defined ADD set "N_IN=0" & set "OUT="
set /a N_IN+=1
set "IN_!N_IN!=!V!"
call :count
goto menu

:do_O
echo.
echo   The folder to write to. It is made when it is not there. a = auto.
set "V="
set /p "V=  Output: "
if not defined V goto menu
set "V=!V:"=!"
if not defined V goto menu
if /i "!V!"=="a" set "OUT=" & goto menu
call :fullpath
if exist "!V!" if not exist "!V!\" set "NOTE=That is a file, not a folder: !V!" & goto menu
set "OUT=!V!"
goto menu

:do_P
if !N_IN! equ 0 set "NOTE=Give an input first: I." & goto menu
echo.
"!EXE!"!INPUTS!!ARGS! --plan >nul
if errorlevel 1 (echo   !C_SET!It would not run as it is: see the line above.!C_END!) else echo   It can run.
goto back

:do_R
if !N_IN! equ 0 set "NOTE=Give an input first: I." & goto menu
echo.
REM stdout is one line, the output folder; everything a person reads is on stderr.
set "ANSWER=%TEMP%\vloopmap-menu-%RANDOM%%RANDOM%.txt"
"!EXE!"!INPUTS!!ARGS! >"!ANSWER!"
set "RC=!errorlevel!"
if "!RC!"=="0" set /p LAST=<"!ANSWER!"
del "!ANSWER!" 2>nul
echo.
if "!RC!"=="0" (echo   Done: !LAST!) else echo   !C_SET!It stopped with exit code !RC!: see above.!C_END!
goto back

:do_E
if not defined LAST set "NOTE=Nothing has been run from here yet." & goto menu
start "" "!LAST!"
goto menu

:do_H
"!EXE!" --help | more
goto back

:do_S
(
    echo # What vloopmap-menu.bat starts with. S in the menu writes it; delete it for the defaults.
    for %%n in (%NAMES%) do if defined S_%%n echo %%n=!S_%%n!
) >"!SAVED!" 2>nul && set "NOTE=Saved. The menu starts with these from now on." || set "NOTE=Could not write !SAVED!"
goto menu

:do_D
for %%n in (%NAMES%) do set "S_%%n="
set "NOTE=Back to the defaults. S keeps them for next time."
goto menu

:back
echo.
set /p "K=  Enter for the menu: "
goto menu

REM ---------------------------------------------------------------- numbers
:set_1
echo.
echo   auto   all of them, unless the set is too large for a good size: then vfold
echo          picks the ones that cover it
echo   all    every photo, at whatever size that takes (--no-fold)
echo   300    vfold picks that many
call :ask FOLD int "all"
goto menu
:set_2
echo.
echo   Long side the photos are worked at: 512, 448, 384, 320 or 256. Larger is finer and
echo   needs more memory and time. auto steps down until it fits and a pass is quick.
call :ask SIZE int
goto menu
:set_3
echo.
echo   Most passes through the model. It stops sooner by itself, usually after 4 to 8.
call :ask PASSES int
goto menu
:set_4
call :flip FIXED yes
goto menu
:set_5
echo.
echo   It counts as settled once a pass moves the result less than this.
call :ask CUTOFF num
goto menu
:set_6
echo.
echo   Minutes the whole run is held to. 0 is no limit.
call :ask MINUTES int
goto menu
:set_7
echo.
echo   Share of the least trusted points left out, 0 to 1. 0 keeps them all.
call :ask CONF num
goto menu
:set_8
echo.
echo   all, none, or some of: ply glb las colmap transforms (commas or spaces between).
echo   colmap holds a copy of every photo, which is most of the disk a run takes.
call :ask FORMATS text
if defined S_FORMATS set "S_FORMATS=!S_FORMATS: =,!"
goto menu
:set_9
call :flip REFINE no
goto menu
:set_10
call :flip KEEP yes
goto menu
:set_11
call :flip BACKEND cuda vulkan vulkan-plain
goto menu
:set_12
echo.
echo   Plan for this much free video memory, in MiB, and do not ask the card.
call :ask VRAM int
goto menu
:set_13
call :flip SKY yes no
goto menu
:set_14
call :flip PPISP yes no
goto menu
:set_15
call :flip PEOPLE yes
goto menu
:set_16
echo.
echo   Left out around people, in percent of the photo's long side, 0 to 20.
call :ask MARGIN num
goto people
:set_17
echo.
echo   How sure vmask has to be of a person, 0.05 to 1. Lower leaves out more.
call :ask SURE num
:people
if not defined S_PEOPLE set "NOTE=This counts once 15 (Leave out people) is yes."
goto menu
:set_18
echo.
echo   Frames taken from video, in all.
call :ask FRAMES int
goto menu
:set_19
echo.
echo   Share of the frame the picture moves between two frames taken, such as 0.15.
call :ask MOVE num
goto menu
:set_20
call :flip THIN no
goto menu
:set_21
echo.
echo   How wide a circular fisheye sees, in degrees. off works such photos as they are.
call :ask FISHEYE int "off"
goto menu
:set_22
call :flip PANO no
goto menu
:set_23
call :flip STRETCH yes
goto menu
:set_24
echo.
echo   Anything else for vloopmap, as it would be typed after its name (H lists it).
call :ask EXTRA text
goto menu

REM ---------------------------------------------------------------- helpers

REM :ask NAME int|num|text ["word"]   Enter keeps what is set, a unsets it.
:ask
set "V="
set /p "V=  New value (a = back to the default, Enter = leave it): "
if not defined V goto :eof
set "V=!V:"=!"
if not defined V goto :eof
if /i "!V!"=="a" set "S_%1=" & goto :eof
if /i "!V!"=="auto" set "S_%1=" & goto :eof
if not "%~3"=="" if /i "!V!"=="%~3" set "S_%1=%~3" & goto :eof
if "%2"=="text" set "S_%1=!V!" & goto :eof
set "DIGITS=0123456789"
if "%2"=="num" set "DIGITS=0123456789."
set "BAD="
for /f "delims=%DIGITS%" %%x in ("!V!") do set "BAD=1"
if "!V!"=="." set "BAD=1"
if defined BAD set "NOTE=Not a number: !V!" & goto :eof
set "S_%1=!V!"
goto :eof

REM :flip NAME a b ...   the next of: default, a, b, ...
:flip
set "NEXT=%2"
if not defined S_%1 goto flipped
set "NEXT="
set "HIT="
for %%v in (%2 %3 %4) do (
    if defined HIT if not defined NEXT set "NEXT=%%v"
    if "!S_%1!"=="%%v" set "HIT=1"
)
:flipped
set "S_%1=!NEXT!"
goto :eof

REM :row n "label" NAME default  n "label" NAME default
:row
call :cell %1 %2 %3 %4
set "LEFT=!CELL!"
call :cell %5 %6 %7 %8
echo  !LEFT! !CELL!
goto :eof

:cell
set "T= %~1"
set "L=!T:~-2!  %~2                    "
set "V=%~4"
set "C=!C_DIM!"
if defined S_%3 set "V=!S_%3!" & set "C=!C_SET!"
if not "!V:~13!"=="" set "V=!V:~0,10!..."
set "V=!V!              "
set "CELL=!L:~0,23!!C!!V:~0,14!!C_END!"
goto :eof

REM V as a whole path with no \ at its end, which would escape the quote after it.
:fullpath
if not "!V:~1,1!"==":" if not "!V:~0,2!"=="\\" for %%A in ("!V!") do set "V=%%~fA"
if "!V:~-1!"=="\" if not "!V:~-2,1!"==":" set "V=!V:~0,-1!"
goto :eof

REM Photos in the folder, when the input is one folder.
:count
set "COUNT="
if not !N_IN! equ 1 goto :eof
if not exist "!IN_1!\" goto :eof
set /a COUNT=0
for /f "eol=| delims=" %%f in ('dir /b /a-d "!IN_1!" 2^>nul ^| "%SystemRoot%\System32\findstr.exe" /i /l /e ".jpg .jpeg .png"') do set /a COUNT+=1
goto :eof

REM INPUTS and ARGS: the command line, each part with a space before it.
:command
set "INPUTS="
for /l %%i in (1,1,!N_IN!) do set "INPUTS=!INPUTS! "!IN_%%i!""
set "ARGS="
if defined OUT set "ARGS= -o "!OUT!""
REM Two folders and no -o would be read as an input and an output.
if not defined OUT if !N_IN! gtr 1 set "ARGS= -o "!IN_1!_set_out_loopmap""
if "!S_FOLD!"=="all" (set "ARGS=!ARGS! --no-fold") else if defined S_FOLD set "ARGS=!ARGS! --fold !S_FOLD!"
if defined S_SIZE set "ARGS=!ARGS! --size !S_SIZE!"
if defined S_PASSES set "ARGS=!ARGS! --passes !S_PASSES!"
if defined S_FIXED set "ARGS=!ARGS! --fixed"
if defined S_CUTOFF set "ARGS=!ARGS! --cutoff !S_CUTOFF!"
if defined S_MINUTES set "ARGS=!ARGS! --minutes !S_MINUTES!"
if defined S_CONF set "ARGS=!ARGS! --conf !S_CONF!"
if defined S_FORMATS set "ARGS=!ARGS! --formats !S_FORMATS!"
if defined S_REFINE set "ARGS=!ARGS! --no-refine"
if defined S_KEEP set "ARGS=!ARGS! --keep-prep"
if defined S_BACKEND set "ARGS=!ARGS! --backend !S_BACKEND!"
if defined S_VRAM set "ARGS=!ARGS! --vram !S_VRAM!"
if "!S_SKY!"=="yes" set "ARGS=!ARGS! --sky"
if "!S_SKY!"=="no" set "ARGS=!ARGS! --no-sky"
if "!S_PPISP!"=="yes" set "ARGS=!ARGS! --ppisp"
if "!S_PPISP!"=="no" set "ARGS=!ARGS! --no-ppisp"
if defined S_PEOPLE set "ARGS=!ARGS! --people"
if defined S_PEOPLE if defined S_MARGIN set "ARGS=!ARGS! --people-margin !S_MARGIN!"
if defined S_PEOPLE if defined S_SURE set "ARGS=!ARGS! --people-conf !S_SURE!"
if defined S_FRAMES set "ARGS=!ARGS! --frames !S_FRAMES!"
if defined S_MOVE set "ARGS=!ARGS! --move !S_MOVE!"
if defined S_THIN set "ARGS=!ARGS! --no-thin"
if "!S_FISHEYE!"=="off" (set "ARGS=!ARGS! --no-fisheye") else if defined S_FISHEYE set "ARGS=!ARGS! --fisheye !S_FISHEYE!"
if defined S_PANO set "ARGS=!ARGS! --no-pano"
if defined S_STRETCH set "ARGS=!ARGS! --stretch"
if defined S_EXTRA set "ARGS=!ARGS! !S_EXTRA!"
goto :eof
