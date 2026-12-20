# ENB-D-26-09157 修訂實驗：學校電腦任務資料夾

這個資料夾讓另一台 Windows 電腦代跑三項需要 GPU 的實驗。三項都**只產生預測檔**，評分一律回到原本的電腦做。

## 一、三項任務

| 任務 | 內容 | 預估 GPU 時間（RTX 3090） | 批次檔 |
|---|---|---|---|
| A | 前瞻驗證：Chronos-2 與 TimesFM 3.0 對三組未見資料的預測（三種天氣設定） | 約 2 小時 | `01_run_A.bat` |
| B | 回溯資料（BDG2 2017、COFACTOR 2021）在事前天氣設定下的基礎模型預測 | 約 3 小時 | `02_run_B.bat` |
| C | 深度模型：重現檢查 → 16 個模型補兩個種子 → 四個家族調參 → 選定設定補種子 | 約 26–43 小時 | `03_run_C.bat` |

`run_all.bat` 會依序跑 A、B、C。

## 二、電腦需求

- Windows 10 或 11，NVIDIA GPU 顯示記憶體 24 GB 以上，驅動程式建議 570 版以上（套件使用 CUDA 12.8）。
- Python 3.12（從 python.org 安裝，安裝時勾選 py launcher）。
- 可上網（安裝套件時需要連 PyPI 與 download.pytorch.org）。
- 磁碟空間約 90 GB（資料約 9 GB、套件約 6 GB、結果與模型檔約 40–70 GB）。
- **需要一個真正的 F: 磁碟區**。原實驗的程式以絕對路徑 `F:\chatgpt\…\research_20261009\…` 核對每個檔案的雜湊，路徑必須一模一樣。
  - 電腦本來就有 F: 槽：直接使用，資料會放在 `F:\chatgpt\` 底下。
  - 電腦沒有 F: 槽：安裝腳本會建立一個虛擬磁碟檔 `ENB_F.vhdx` 並掛成 F:，這一步需要**系統管理員權限**。
  - `subst F:` 這種對應**不能用**，程式會解析出實際路徑而核對失敗。

## 三、步驟

1. 把整個資料夾下載到學校電腦（四個 `payload_*.zip` 不必自己解壓縮）。
2. 對 `00_setup.bat` 按右鍵選「以系統管理員身分執行」。它會依序：確認或建立 F: 槽、解壓縮並逐檔核對雜湊、建立 Python 環境並安裝固定版本的套件、檢查 GPU、跑一個兩步的 CPU 小測試。看到 `SETUP_OK` 才算完成。
   - 虛擬磁碟預設建立在系統槽的 `\ENB_F\`。要放別的磁碟，請在命令列執行：`00_setup.bat --vhd-dir D:\ENB_F`（路徑請用英文）。
3. 執行 `run_all.bat`（或分別執行 `01`、`02`、`03`）。視窗請保持開啟，並先關閉電腦的睡眠與休眠。
4. 隨時可執行 `status.bat` 看進度。
5. 跑完後執行 `04_collect_results.bat`，會在 `results\` 產生 `results_A_*.zip`、`results_B_*.zip`、`results_C_*.zip`。把 `results\` 資料夾上傳回雲端即可。模型檔（數十 GB）不會打包，留在學校電腦上。

電腦重新開機後，虛擬磁碟需要重新掛載：以系統管理員身分執行 `mount_F.bat`。

## 四、中斷與續跑

- 已完成的工作會自動跳過，所以重新執行批次檔就會從下一個工作接著跑。
- **正在跑的那一個工作若被中斷，會留下不完整的輸出資料夾。程式不會覆寫它，會回報 `NEEDS_INSPECTION` 並跳過。** 請不要自行刪除或重跑，把 `logs\` 一起帶回來即可，缺的工作可以之後補。
- 任務 C 連續三個工作失敗會自動停止。
- 任務 C 的第一階段是「重現檢查」：用原種子重跑一部分工作，和原本的結果比對。比對規則是實驗開始前就寫定的；若未通過，流程會停在這裡並印出原因，**請不要手動繼續**，把結果帶回來判讀。

## 五、資料夾內容

| 檔案 | 說明 |
|---|---|
| `payload_0_common.zip` | Chronos-2 與 TimesFM 3.0 的權重與共用程式 |
| `payload_A_prospective_foundation.zip` | 任務 A 的執行程式、歷史面板與天氣共變數 |
| `payload_B_exante_foundation.zip` | 任務 B 的執行程式與事前天氣面板 |
| `payload_C_deep_models.zip` | 任務 C 的凍結程式、第三方原始碼、訓練面板、開發資料與原始執行結果 |
| `tools\` | 安裝、執行、回收結果的腳本，套件清單 `requirements_frozen.txt`，檔案清單 `payload_manifest.csv` |

## 六、關於評估完整性

- 資料夾內**沒有**任何原始資料集、評分程式的輸出，也沒有前瞻驗證預測窗的目標值檔案。任務 A 的面板只含各預測起點之前的歷史讀值與天氣共變數；依已封存的協定，較晚起點的歷史本來就包含較早預測窗的讀值。
- 任務 A 的預測帶回後，才在原本的電腦上組合、計算雜湊、封存，然後評分一次。
- 任務 C 只使用開發資料（ASHRAE 2016、CU-BEMS 2019）。
- 請不要修改 F: 槽上的任何程式或資料檔；任何更動都會讓雜湊核對失敗。

## 七、常見狀況

| 訊息 | 處理 |
|---|---|
| `This computer has no drive F: … needs administrator rights` | 用系統管理員身分重新執行 `00_setup.bat` |
| `F: is a network or optical drive` | 請先把該磁碟改成別的代號，讓 F: 空出來 |
| `torch does not see a CUDA GPU` | 更新 NVIDIA 驅動程式後重新執行 `00_setup.bat` |
| `Less than 12 GiB GPU memory free` | 關閉其他佔用 GPU 的程式；基礎模型推論有這條固定規則 |
| `PREFLIGHT_FAILED` 或 `The pin check failed` | 檔案與原始版本不同，請重新下載壓縮檔再執行安裝 |
| `REPRODUCTION_NEEDS_INSPECTION` | 重現檢查未通過預定規則，請執行 `04_collect_results.bat` 並帶回結果 |
