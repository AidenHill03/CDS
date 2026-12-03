## What's new since 1.0.0-rc.1

- **Plane keys.** With a plane active (the one you last clicked, outlined), the digit keys pick its mode — **1–8** on the parameter plane, **1–5** on the dynamical plane, in View-menu order, number pad too — and **R** resets its view (⌘0 / Ctrl+0 still works). They replace ⌘1–8 and ⇧⌘1–5: on macOS, ⇧⌘3/4/5 are the system's screenshot keys and never reached the app. The keys never act while you type in a field, and are the same on every platform.
- **Send Feedback.** Help ▸ Send Feedback… opens a report prefilled with the version, OS, engine, GPU, formula and *a*, which you can edit, then report a bug on GitHub or send it by email. Nothing is sent without you.
- **Info is F1.** Its ⌘? shortcut never worked on macOS (the system keeps it for Show Help menu) and is gone.

## Downloads

| Zip | For |
|---|---|
| `ProjectPhoenix-macOS.zip` | Macs with Apple Silicon (M1 and later) |
| `ProjectPhoenix-macOS-Intel.zip` | Intel Macs |
| `ProjectPhoenix-Windows.zip` | Windows (64-bit) |
| `ProjectPhoenix-Linux.zip` | Linux (x86-64) |

## First launch

These builds are not signed with an Apple Developer ID or a Windows code-signing certificate, so the first launch needs one extra step.

**macOS.** Unzip, move `Project Phoenix.app` to Applications, and double-click it. macOS refuses the first time ("Apple could not verify…"): click **Done**, open **System Settings ▸ Privacy & Security**, scroll to the message about Project Phoenix, click **Open Anyway** and confirm. From then on it opens normally.

If macOS says the app **"is damaged and can't be opened"**, remove the quarantine flag the download added, then open it again:

```
xattr -dr com.apple.quarantine "/Applications/Project Phoenix.app"
```

**Windows.** Unzip and run `Project Phoenix.exe` (keep the whole folder together). If SmartScreen shows "Windows protected your PC", click **More info**, then **Run anyway**.

**Linux.** Unzip and run `Project Phoenix` from the extracted folder.
