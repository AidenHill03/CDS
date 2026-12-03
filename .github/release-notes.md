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
