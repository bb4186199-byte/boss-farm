# Boss Farm for Anime Champions X

**[Download the installer](https://github.com/bb4186199-byte/boss-farm/releases/latest)** (BossFarmSetup.exe, no Python needed), or run it from the source as below.

## Start
New here? See `READ ME FIRST.txt` for installing Python and the first start. Then double-click `Start Macro.bat`. Open Roblox (windowed or borderless), stand near the bosses, press **Start**.
**F8** stops at once, **F9** pauses/resumes. Both work while Roblox has focus.

## Before the first real run
1. Turn on every champion's **Auto Ability** (the loop icon) in the game. It has no hotkey.
2. Repair the boss portal yourself. The macro never spends Gold or Robux.
3. With a **BOSS** marker on screen, press **Test detection**. The log lists everything it read, and
   `debug/last_detection.png` shows where. Repeat at the portal menu, in a fight and on the
   victory screen.
4. If the victory or defeat wording isn't in `victory_texts` / `death_texts` in `config.json`, add it.
   Restart the macro after editing the file.
5. If the HP number is outside the blue box in that picture, use **Calibrate > Boss HP area**.

The boss marker (red horned helmet) is already recognised. If your window size makes it fail, re-box it
with **Calibrate > Boss marker icon**.

The castle world's boss portal is recognised too. In another world, box that portal with
**Calibrate > Add portal (new world)**. Portals of other worlds are kept (`templates/portal_2.png` ...).

Optional, under **Calibrate**: box the Auto Ability icon while it is off, and the macro will turn it back on.

## Daily counter tab
Watches the Auto Raid screen every 3 seconds and sends one Discord message when no raids are left:
when it says "Daily limit reached" or "X left today" reaches 0, with a picture of the rewards panel if it is on screen. The picture is never saved on
your PC. It re-arms when the number goes up again. It works on its own or next to the boss farm.
1. In Discord: Edit Channel > Integrations > Webhooks > New Webhook > Copy Webhook URL.
2. Paste it in the tab and press **Save and send a test message**.
3. To @ people, put their user IDs in **Who to @**, separated by commas (Discord Settings > Advanced >
   Developer Mode, then right-click a person > Copy User ID).
4. Press **Start watching**. The text has to be visible in Roblox, which must not be minimised.

If several counters are on screen, use **Pick counter area**. The link is saved in `discord.json`:
don't share that file.

## AFK counter tab
Sends a picture of the AFK screen ("Anti-AFK is active") to Discord each time its timer reaches a full
hour, with the link and @ list from the Daily counter tab. If that screen is still gone 10 minutes after
an hour should have passed, it sends one warning instead. `afk_every_hours`: 2 = every second hour.

## Phone tab
Shows Roblox live in your phone's browser, watch only. Press **Start streaming** and scan the QR code with
a phone on the same Wi-Fi. If Windows asks about the firewall, allow it for the type of network you are on
(Private or Public). The link contains a secret, saved in `phone.json`: don't share either. **Scan QR** on the page
reads a QR code from a photo and shows its link; the photo is never saved. Don't forward
the port on your router; to watch
away from home, install Tailscale on both devices with the same account and choose **Away from home** in the
tab. It then sends fewer and smaller pictures (`phone_away_fps`);
the **Save data / Smooth** button on the page switches to the full rate.

## Common changes in config.json
| Setting | Use |
|---|---|
| `auto_attack_key` | `t`, as shown on the in-game Auto button |
| `portal_labels` | the text floating over the boss portal |
| `ignore_regions` | screen areas never read (default: chat and the left menu buttons) |
| `forbidden_words` | words that block all clicking; remove one if it is always on your screen |
| `refocus_after` | seconds before the macro brings Roblox back to the front; 0 = never |

## How it behaves
- A win counts only on a victory text, HP reaching 0, or the HP bar vanishing below 12%.
- When a fight starts it turns Auto Attack on and walks forward for the time set by the slider in
  the app, then stays there.
- Then it waits for the chest to appear, follows the white arrows to it, holds E, clicks to continue, and presses **Return** or **Next World**:
  pick which with the switch in the app. You can change it while the macro runs.
- It saves pictures of the fight and result screen to `debug/` (`snapshot_every`: 0 turns most off).
- After four failures in a row it resets your character (`reset_character_when_stuck`).

## Setup.exe
`tools/setup/build.py` makes an installer that needs no Python (steps are at the top of that file). The installed
program keeps its settings and logs in `%LOCALAPPDATA%\BossFarm`.

## Tests
`.venv\Scripts\python.exe -m pip install pytest`, then `.venv\Scripts\python.exe -m pytest tests`.
They run the macro against a simulated game. Many also need real screenshots (`tests/real_*.png`), which
are not in the repository because they show a private game session.
