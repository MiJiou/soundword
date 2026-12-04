# soundword

用 Rust 撰寫的語音轉文字工具：把**錄音檔或影片檔**中說的話轉成文字／字幕。

- **準確**：使用 OpenAI Whisper 模型（預設 `large-v3-turbo`，準確度接近最大的 large-v3），beam search 解碼
- **快速**：底層為 [whisper.cpp](https://github.com/ggml-org/whisper.cpp)（C/C++ 實作，支援 AVX2/AVX-512、CUDA、Metal、Vulkan），內建 VAD 跳過靜音段
- **支援任何格式**：mp3, wav, m4a, flac, ogg, opus, mp4, mkv, mov, avi, webm…（透過 ffmpeg 解碼）
- **中文友善**：自動輸出台灣正體中文（可選香港繁體／簡體），可用提示詞提升人名、術語準確度
- **多種輸出**：`txt`、`srt`、`vtt` 字幕、`json`、`tsv`
- **長檔案自動分段**：自動在聲音最空白的地方切開處理，幾小時的錄音也只用固定少量記憶體
- 支援 99 種語言、自動偵測語言、可翻譯成英文、一次處理多個檔案

## 安裝

需要：
1. [Rust](https://rustup.rs/)
2. `cmake` 與 C/C++ 編譯器（編譯 whisper.cpp 用）
3. `ffmpeg`（執行時解碼影音用）

```bash
# Windows
winget install ffmpeg Kitware.CMake
# macOS
brew install ffmpeg cmake
# Ubuntu / Debian
sudo apt install ffmpeg cmake build-essential clang
```

編譯並安裝（會得到 `soundword` 命令列版與 `soundword-gui` 視窗版兩個程式，只用 CPU）：

```bash
cargo install --path .
```

Linux 編譯視窗版另外需要：`sudo apt install libxkbcommon-dev libgtk-3-dev`（若編譯時缺少）。

有 GPU 時開啟對應加速，速度可快 5~20 倍：

```bash
cargo install --path . --features cuda     # NVIDIA（需 CUDA Toolkit）
```

```bash
cargo install --path . --features metal    # Apple Silicon Mac
```

```bash
cargo install --path . --features vulkan   # AMD / Intel / NVIDIA（需 Vulkan SDK）
```

## 視窗版（拖放檔案）

```bash
soundword-gui
```

![視窗畫面](docs/screenshot.png)

- **把錄音檔或影片檔拖進視窗**就會自動開始轉換，可一次拖入多個檔案或整個資料夾
- 也可以**把檔案直接拖到 `soundword-gui` 程式圖示上**（Windows 可在桌面建立捷徑，把檔案拖到捷徑上）
- 辨識過程中即時顯示文字，完成後可「📋 複製文字」或「📁 開啟資料夾」
- 左側可選模型、語言、中文字形、輸出格式、輸出位置、提示詞；設定會自動記住
- 第一次使用會自動下載模型（約 1.5 GB），之後就能離線使用

Linux 執行視窗版需要系統有 `libxkbcommon-x11`（一般桌面環境都已內建）。

## 命令列版

第一次執行會自動下載模型（`large-v3-turbo` 約 1.5 GB），也可以先下載：

```bash
soundword download
```

```bash
# 轉成文字 + SRT 字幕（輸出在原檔旁邊：會議錄音.txt、會議錄音.srt）
soundword 會議錄音.m4a

# 影片轉字幕，指定中文、輸出到 字幕/ 資料夾
soundword 影片.mp4 -l zh -f srt,vtt -o 字幕/

# 一次處理多個檔案
soundword *.mp3 -l en

# 加入專有名詞提示，提升人名、術語準確度
soundword 訪談.wav -l zh --prompt "受訪者：王小明、陳大文。主題：半導體、台積電"

# 速度優先（greedy 解碼 + 量化模型）
soundword download large-v3-turbo-q5_0
soundword 講座.mp3 -m large-v3-turbo-q5_0 --fast

# 列出模型
soundword models
```

### 主要參數

| 參數 | 說明 | 預設 |
|---|---|---|
| `-m, --model` | 模型名稱或 `.bin` 路徑 | `large-v3-turbo` |
| `-l, --language` | 語言代碼 `zh` `en` `ja` … 或 `auto` | `auto` |
| `-f, --format` | 輸出格式，逗號分隔：`txt,srt,vtt,json,tsv` | `txt,srt` |
| `-o, --output-dir` | 輸出資料夾 | 與輸入檔相同 |
| `--chinese` | 中文字形 `tw` `hk` `cn` `none` | `tw` |
| `-p, --prompt` | 提示詞（專有名詞、人名） | |
| `-b, --beam-size` | beam search 寬度，越大越準越慢 | `5` |
| `--fast` | greedy 解碼，約快 1.3~2 倍 | |
| `--normalize` | 音量正規化（音量小、忽大忽小的錄音） | |
| `--chunk-minutes` | 自動分段長度（分鐘），0 = 不切 | `10` |
| `--max-len` | 每段字幕最大字元數 | 不限 |
| `--translate` | 翻譯成英文 | |
| `--no-vad` | 關閉靜音偵測 | |
| `-t, --threads` | 執行緒數 | CPU 核心數 |
| `-q, --quiet` | 不即時顯示辨識結果 | |
| `--stdout` | 純文字結果同時輸出到標準輸出 | |

環境變數：`SOUNDWORD_MODELS` 指定模型資料夾，`SOUNDWORD_MODEL` 指定預設模型。

## 提升準確度的建議

1. **指定語言**（`-l zh`）：避免語言誤判，也比自動偵測快。
2. **使用 `--prompt`** 放入會出現的人名、公司名、專業術語。
3. 用較大的模型：`large-v3-turbo`（推薦）或 `large-v3`（最準、最慢）。
4. 錄音音量不穩時加 `--normalize`。
5. 中英夾雜的內容可用 `-l zh`，Whisper 會保留英文單字。

## 長檔案自動分段

長錄音不會一次全部讀進記憶體，而是邊解碼邊辨識：

1. 每累積約 10 分鐘的音訊，就在最後 2 分鐘內找出**聲音最空白（能量最低）的 0.5 秒**，在那裡切開，避免把字切斷。
2. 每段結尾的最後 30 秒先不採用，下一段從那裡的**句首**重新辨識，避免切在句子中間造成漏字或模型「腦補」。
3. 前一段結尾的文字會作為下一段的提示，讓上下文連貫；時間軸自動接回原始位置。

因此記憶體用量固定（約 40 MB 音訊緩衝 + 模型），與檔案長度無關，也沒有長度上限。
可用 `--chunk-minutes`（視窗版：「自動分段」）調整，設為 0 則不分段。

## 模型一覽

| 名稱 | 大小 | 說明 |
|---|---|---|
| `tiny` / `base` | 75 / 142 MB | 最快，準確度低，適合測試 |
| `small` | 466 MB | 速度與準確度平衡 |
| `medium` | 1.5 GB | 準確度高 |
| `large-v3` | 2.9 GB | 準確度最高，最慢 |
| **`large-v3-turbo`** | 1.5 GB | ★ 推薦：接近 large-v3 準確度，速度快很多 |
| `large-v3-turbo-q8_0` | 834 MB | 8-bit 量化，幾乎無損 |
| `large-v3-turbo-q5_0` | 547 MB | 5-bit 量化，CPU 上最快的高準確度選擇 |

模型預設存放於：Linux `~/.cache/soundword/models`、macOS `~/Library/Caches/soundword/models`、Windows `%LOCALAPPDATA%\soundword\models`。

## 專案結構

```
src/
├── bin/soundword-gui.rs  視窗版（拖放檔案）
├── lib.rs         共用核心
├── main.rs        命令列介面、批次處理
├── audio.rs       ffmpeg 串流解碼成 16 kHz 單聲道 PCM
├── split.rs       找出最空白處的自動分段
├── transcribe.rs  whisper.cpp 辨識、分段接續、VAD、中文字形轉換
├── output.rs      txt / srt / vtt / json / tsv 輸出
└── models.rs      模型清單與下載
```
