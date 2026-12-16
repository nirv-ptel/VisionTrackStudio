VisionTrack Studio 1.3 - Railway Edition
=========================================

Start
-----
Double-click "VisionTrack Studio.exe".

Nothing else needs to be installed. Python is NOT needed on this PC
(the software carries its own runtime), so it works whatever Python
version - or no Python - the PC has.

Requirements: Windows 10 or 11, 64-bit, 8 GB RAM or more recommended.

Editions
--------
GPU edition (VisionTrack_Studio_v1.3_Windows_GPU.zip)  - recommended
  - Uses the NVIDIA graphics card automatically when the PC has one:
    GeForce GTX 900 / 10xx / 16xx and RTX 20 / 30 / 40 series and similar
    workstation cards. Training and tracking are many times faster.
  - Needs NVIDIA driver 528 or newer (most PCs from 2023 on already have it).
  - On a PC without an NVIDIA card it simply runs on the CPU.
  - About 5 GB free disk space after unzipping (zip 3 GB).

GPU edition for RTX 50 series (VisionTrack_Studio_v1.3_Windows_GPU_RTX50.zip)
  - For the newest cards (RTX 5050 ... 5090); also works on GTX 16xx and
    RTX 20 - 40. Needs NVIDIA driver 580 or newer.

CPU edition (VisionTrack_Studio_v1.3_Windows_CPU.zip)
  - Smaller (about 1.3 GB after unzipping, zip 0.7 GB), always uses the CPU.

If a PC has an NVIDIA card but the app shows "CPU mode - GPU not used",
hover over that text (bottom-left) or open Settings: it names the card,
its driver version and what to do (update the driver, or use the other
GPU edition).

Which device is used is shown at the bottom-left of the app
("GPU ..." or "CPU mode") and in Settings.

Installing on another PC
------------------------
1. Copy the zip (or this whole folder) to the PC.
2. Unzip it to any folder, e.g.  D:\VisionTrack Studio
3. Open the folder and double-click "VisionTrack Studio.exe".
4. Optional desktop icon: right-click "VisionTrack Studio.exe" >
   Send to > Desktop (create shortcut).

Keep all files together - the .exe needs the "_internal" folder next to it.

Where your work is saved
------------------------
projects\   your projects (images, labels, datasets, trained models)
weights\    AI model files (the main ones are already included)
settings.json and logs\ are created on first start.

If the folder is read-only (for example inside C:\Program Files), the
software saves these in  %LOCALAPPDATA%\VisionTrack Studio  instead.

Moving a project from another PC: copy its folder (e.g. projects\Railview)
into the "projects" folder here, then use Open project in the app.

Good to know
------------
- Extra AI models (larger YOLO / YOLOE / SAM 2.1) are downloaded the first
  time you choose them, so that needs an internet connection.
- Windows SmartScreen may say "Windows protected your PC" the first time,
  because the program is not signed. Click "More info" > "Run anyway".
- If something goes wrong, the details are in logs\errors.log.
