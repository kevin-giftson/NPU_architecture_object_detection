# Helmet detection board: testing guide

The Radxa board watches a USB webcam, checks whether each person is wearing a safety helmet, and shows the live video in a web browser. All detection happens on the board. Your laptop only shows the video.

- **Green box, `helmet_on`**: helmet worn on the head
- **Red box, `no_helmet`**: bare head. A red **NO HELMET: n** banner also appears.
- A helmet held in the hand should not count as wearing one.

## What you need

- The Radxa board, its power supply and USB hub, and the USB webcam
- An Ethernet cable to your router (easiest for the first start)
- A laptop with internet
- From the owner: Tailscale access and the board's login password

## Part 1: First-time setup

### 1. Connect the board

1. Plug the webcam into the board's USB hub.
2. Connect the Ethernet cable from the hub's network port to your router.
3. Plug in the power and wait 2 minutes.

The board does not know your Wi-Fi yet, so use the cable first. Wi-Fi setup is in Part 4.

### 2. Install Tailscale on your laptop

1. Download it from https://tailscale.com/download and install it.
2. Sign in with the access the owner gave you.

### 3. Check that the board is online

Open PowerShell (Windows) or Terminal (Mac/Linux) and run:

```
tailscale status
```

Find the line `radxa-cubie-a7z`. It must not say `offline`. The number at the start of that line is the board's address. Use it in place of `BOARD_IP` in every command below.

```
tailscale ping BOARD_IP
```

You should see `pong from radxa-cubie-a7z`.

## Part 2: Run the helmet detection

### 4. Log in to the board

```
ssh radxa@BOARD_IP
```

- If it asks `(yes/no)`, type `yes`.
- Type the board password. Nothing appears while you type; that is normal.

You are now typing on the board.

### 5. Check the camera

```
ls /dev/v4l/by-id/
```

You should see a name ending in `video-index0`. If not, unplug the webcam, plug it in again and repeat.

### 6. Start it

```
cd ~/yolo26_stream_a733
./run_stream.sh
```

Look for these lines:

- `Model: model/helmet_webcam_y26s_pcq_a733.nb` (the newest helmet model)
- `[model] 2 classes: helmet_on no_helmet`
- `[cam] ... opened: 640x480`
- `[http] serving on http://...:8080/`

A `[stats]` line then appears every second. Leave this window open.

### 7. Watch the video

On your laptop, open this in Chrome or Edge:

http://BOARD_IP:8080/

### 8. Stop it

Press **Ctrl + C** in the window from step 6.

### 9. Shut down before unplugging

```
sudo poweroff
```

Wait 20 seconds, then remove the power. Pulling the plug while it runs can damage the SD card.

## Part 3: What to test

Stand where the camera sees your head clearly, in good light.

| # | Test | Expected result |
|---|---|---|
| 1 | No helmet | Red `no_helmet` box and red banner |
| 2 | Helmet on | Green `helmet_on` box, no banner |
| 3 | Helmet held in the hand | Red box on the head, no green box on the helmet |
| 4 | Two people, one with a helmet | One green box and one red box |
| 5 | Repeat 1 and 2 close up, at 1 m, 2 m and 4 m | Same result; note where it starts to fail |
| 6 | Turn the head sideways, then face away | Same result |
| 7 | Dim light | May be slower or miss people |
| 8 | A helmet that is not yellow | Not trained for this; note what happens |

For each failure, save a picture from http://BOARD_IP:8080/snapshot.jpg and note the distance, the light and the helmet colour. These pictures are useful for improving the model.

**Known limits:** the newest model was trained only on yellow helmets, with a small number of people and rooms. Mistakes with other colours, new people or new places are likely.

## Part 4: Useful extras

Run these on the board, after step 4.

**Keep it running after you close the window**

```
cd ~/yolo26_stream_a733
nohup ./run_stream.sh > stream.log 2>&1 &
```

See its messages: `tail -n 20 ~/yolo26_stream_a733/stream.log`

Stop it: `pkill -INT -x yolo26_stream`

It does not start by itself after a restart. Repeat steps 4 to 6.

**Change the sensitivity** (normal is 0.4)

```
./run_stream.sh -s 0.3    # finds more, more false alarms
./run_stream.sh -s 0.5    # fewer false alarms, may miss some
```

**Compare with the earlier helmet model** (trained on building-site photos, several helmet colours, weak at close range)

```
MODEL=model/helmet_y26s_pcq_a733.nb LABELS=helmet.labels ./run_stream.sh
```

**Connect the board to your Wi-Fi** (while the cable is still connected)

```
sudo nmcli device wifi list
sudo nmcli --ask device wifi connect "YOUR_WIFI_NAME"
```

Then shut down, remove the cable, power on, and check `tailscale status` again.

## Part 5: If something goes wrong

| Problem | What to do |
|---|---|
| `tailscale status` says `offline` | The board has no internet. Check the power and the cable, wait 2 minutes. Try another router port or restart the board. |
| Board is not in the list at all | Your laptop is on a different Tailscale account. Ask the owner. |
| `Connection timed out` | Same as `offline` above. |
| `Permission denied` | Wrong password. Ask the owner. |
| `cannot open ... via V4L2` | Webcam not found. Replug it and repeat step 5. |
| `bind/listen ... failed: Address already in use` | It is already running. Run `pkill -INT -x yolo26_stream`, then start again. |
| `Tailscale IP not found` | Tailscale is not connected on the board. Run `sudo tailscale up` and start again. |
| Page does not open | Check that step 6 is still running and Tailscale is on on your laptop. |
| Video is frozen | The webcam lost its connection. Replug it; it reconnects within a few seconds. |
| Only about 8 FPS | The webcam slows down in dim light. Add light. |

If you are still stuck, send the owner the last lines printed in the window from step 6.
