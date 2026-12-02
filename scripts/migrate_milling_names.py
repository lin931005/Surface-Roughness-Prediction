"""銑法改名後，把不在 git 裡的照片、模型與紀錄也換成新名稱（每台電腦執行一次即可）。

2026/12 起兩種銑法改名：
    End_Milling（立銑）        -> Down_Milling（順銑）
    Peripheral_Milling（直銑） -> Up_Milling（逆銑）
程式碼與資料清單 git pull 就會更新，但 data/ 的照片和 results/ 的模型、紀錄沒有進 git，
要用這個腳本改名，系統才找得到模型。會處理：
- data/End_Milling、data/Peripheral_Milling 兩個訓練資料夾
- data/example 裡「立銑_」「直銑_」開頭的測試照片
- results/（含 archive/、train_logs/）檔名有舊名稱的模型、meta 與紀錄檔，
  以及 .json、.log、.csv、.txt 檔案內容裡的舊名稱（例如預測紀錄 predictions.csv）

data/original、data/backup-* 是原始資料的備份，維持舊名稱不動。
改名會保留檔案的修改時間（模型的版本號就是修改時間）；改內容前，原檔會先備份到 results/rename_backup/。
已經是新名稱的檔案會直接略過，重複執行也沒關係。

用法：先關閉系統，再執行
    python scripts/migrate_milling_names.py --dry-run   # 只列出要改哪些檔案，不會更動
    python scripts/migrate_milling_names.py
"""
import argparse
import os
import re
import shutil
import socket
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from project_root import ROOT, path
from model_versions import MODEL_FILES, current_path

ID_MAP = [("End_Milling", "Down_Milling"), ("Peripheral_Milling", "Up_Milling")]
PHOTO_MAP = [("立銑_", "順銑_"), ("直銑_", "逆銑_")]
TEXT_EXTS = ('.json', '.log', '.csv', '.txt')
BACKUP_NAME = 'rename_backup'
API_PORT = 2578  # start_app.cmd 啟動後端用的埠


def replace_all(text, pairs):
    for old, new in pairs:
        text = text.replace(old, new)
    return text


def new_text(text):
    """檔案內容裡的舊名稱換成新名稱；「立銑刀」是刀具名稱，維持不變"""
    text = replace_all(text, ID_MAP)
    text = re.sub('立銑(?!刀)', '順銑', text)
    return text.replace('直銑', '逆銑')


def rel(p):
    return os.path.relpath(p, ROOT)


def backend_running():
    try:
        with socket.create_connection(('127.0.0.1', API_PORT), timeout=1):
            return True
    except OSError:
        return False


class Migration:
    def __init__(self, dry_run):
        self.dry_run = dry_run
        self.renamed = 0
        self.edited = 0
        self.problems = []

    def rename(self, src, dst):
        if os.path.exists(dst):
            self.problems.append(f"{rel(dst)} 已經存在，所以沒有把 {rel(src)} 改名，請確認要留哪一個")
            return
        print(f"改名  {rel(src)}  ->  {os.path.basename(dst)}")
        if not self.dry_run:
            try:
                os.rename(src, dst)  # 改名不會動到修改時間
            except OSError as e:
                self.problems.append(f"{rel(src)} 改名失敗（{e}），請關閉正在使用它的程式後再執行一次")
                return
        self.renamed += 1

    def edit(self, file):
        with open(file, 'rb') as f:
            raw = f.read()
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            return
        new = new_text(text)
        if new == text:
            return
        print(f"內容  {rel(file)}")
        if not self.dry_run:
            backup = path('results', BACKUP_NAME, os.path.relpath(file, path('results')))
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                shutil.copy2(file, backup)
            st = os.stat(file)
            try:
                with open(file, 'wb') as f:
                    f.write(new.encode('utf-8'))
            except OSError as e:
                self.problems.append(f"{rel(file)} 寫入失敗（{e}），請關閉正在使用它的程式（例如 Excel）後再執行一次")
                return
            os.utime(file, (st.st_atime, st.st_mtime))  # 維持原本的修改時間
        self.edited += 1

    def run(self):
        # 1. 訓練資料夾
        for old, new in ID_MAP:
            if path('data', old).exists():
                self.rename(path('data', old), path('data', new))

        # 2. 測試照片
        example = path('data', 'example')
        if example.is_dir():
            for name in sorted(os.listdir(example)):
                new_name = replace_all(name, PHOTO_MAP)
                if new_name != name:
                    self.rename(example / name, example / new_name)

        # 3. results/：先改檔案內容，再改檔名；備份資料夾不處理
        for folder, dirs, files in os.walk(path('results')):
            dirs[:] = [d for d in dirs if d != BACKUP_NAME]
            for name in sorted(files):
                file = os.path.join(folder, name)
                if name.lower().endswith(TEXT_EXTS):
                    self.edit(file)
                new_name = replace_all(name, ID_MAP)
                if new_name != name:
                    self.rename(file, os.path.join(folder, new_name))


def main():
    parser = argparse.ArgumentParser(description='銑法改名後，更新不在 git 裡的照片、模型與紀錄的名稱')
    parser.add_argument('--dry-run', action='store_true', help='只列出要改哪些檔案，不會更動')
    args = parser.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')  # 主控台顯示不了的字元印成 ?，不會中斷

    if not args.dry_run and backend_running():
        print(f"後端（埠 {API_PORT}）還在執行，請先關閉系統（start_app.cmd 開的視窗）再執行。")
        return 1

    m = Migration(args.dry_run)
    m.run()

    if m.renamed == m.edited == 0 and not m.problems:
        print("沒有需要更新的檔案，名稱都已經是新的。")
    elif args.dry_run:
        print(f"\n試跑：會改名 {m.renamed} 個、修改內容 {m.edited} 個檔案（這次沒有更動任何檔案）。")
    else:
        print(f"\n完成：改名 {m.renamed} 個、修改內容 {m.edited} 個檔案。")
        if m.edited:
            print(f"修改前的檔案備份在 {rel(path('results', BACKUP_NAME))}，確認系統正常後可以刪除。")

    if not args.dry_run:
        missing = [MODEL_FILES[role] for role in ('Down_Milling', 'Up_Milling') if not current_path(role).exists()]
        if missing:
            m.problems.append(f"results/ 裡找不到 {'、'.join(missing)}，系統會無法預測 Ra，"
                              "請從其他電腦複製 results/ 或重新訓練")
    for problem in m.problems:
        print("注意：" + problem)
    return 1 if m.problems else 0


if __name__ == '__main__':
    sys.exit(main())
