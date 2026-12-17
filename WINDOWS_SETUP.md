# Thesis Project Initial Setup for Windows

## Table of Contents
1. [Windows Subsystem for Linux (WSL) Setup](#windows-subsystem-for-linux-wsl-setup)
2. [Enabling Mirrored Networking](#enabling-mirrored-networking-mode)
3. [Attach USB Camera Port to WSL](#attach-usb-camera-port-to-wsl)

## Windows Subsystem for Linux (WSL) Setup

### What is WSL?
WSL is a Windows feature that allows user to run GNU/Linux environments directly on a Windows machine. It mainly allows the user to:
- Choose between Windows and Linux systems without restarting or partition the disk.
- Execute Linux CLI-only tools, applications and utilities.
- Access to Windows files from Linux.

### Install WSL
To install WSL with Ubuntu 24.04, open an Administrator PowerShell terminal and run the following command:
```powershell
wsl --install -d Ubuntu-24.04
```

Once the installation have finished, **restart** your PC to apply the system features.

### Linux Ubuntu User Account Configuration
1. After your PC restarts, the Linux Ubuntu terminal should open automatically. If it does not, search for Ubuntu in your Windows Start menu and launch it.
2. Wait a minute while the initial setup is complete.
3. The system will prompt you to enter a **new UNIX username and password** to create your user profile.
4. When your user profile is loaded, update your environment packages.
    ```bash
    sudo apt update && sudo apt upgrade -y
    ```
5. Follow the steps to install de [RealSense ROS Wrapper for Ubuntu](https://github.com/realsenseai/realsense-ros#installation-on-ubuntu) into your WSL Linux environment.

## Enabling Mirrored Networking Mode
By default, WSL holds an old NAT (Network Address Translation) that blocks communication with outside interfaces. By enabling Morrored Networking Mode, your Windows host network interfaces will be reflected directly into your Linux environment.

To enable it, open a new PowerShell terminal and run the following command to create the `.wslconfig` file into the respective path:
```powershell
notepad "$env:USERPROFILE\.wslconfig"
```

The system will ask you if you want to edit the file with your text editor program, prompt Yes and write the following lines and save:
```txt
[wsl2]
networkingMode=mirrored
```

Then, in PowerShell, run the following commands:
```powershell
wsl --shutdown
Set-NetFirewallHyperVVMSetting -Name '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -DefaultInboundAction Allow
```

The second line enables incoming traffic to WSL, since Hyper-V firewall blocks it by default when mirrored networking is enabled.

## Attach USB Camera Port to WSL

Since USB ports are not shared with the WSL session, you must use `usbipd` to attach the decive to your WSL session. 

1. Download the latest MSI Installer (`.msi`) from the [dorssel/usbipd-win GitHub Releases](https://github.com/dorssel/usbipd-win/releases/tag/v5.3.0) page and run the installer.

2. Once the installation have finished, connect the RealSense camera and open new PowerShell terminal to run the following commands:
    ```powershell
    usbipd list                             # Check for the BUSID for the RealSense and copy it
    usbipd bind --busid <BUSID> -f          # Forces to bind device so it can be shared with WSL
    usbipd attach --wsl --busid <BUSID>     # Attach the device to WSL
    ```

3. Open a new Administrator PowerShell terminal and start a new WSL session:
    ```powershell
    wsl --cd ~
    ```

4. Verify that the RealSense appears in WSL:
    ```bash
    lsusb
    ```

5. Once the ROS package is built, launch the RealSense node. You should see the log that the RealSense Node is ready.
    ```bash
    ros2 launch realsense2_camera rs_launch.py
    ```

***Note***: *Everytime you start a new session, connect your camera to another port, or reconnect it to the same port you must check if the device is **Attached**. If not (Shared or Not Attached), RealSense will log that it could not find a device, and you must attach it again and relaunch the node.*
