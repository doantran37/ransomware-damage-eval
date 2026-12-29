"""
Chuẩn bị dữ liệu MalBehavD-V1 cho thí nghiệm ransomware detection + response.

Chạy:  py prepare_malbehavd.py
(đặt file này cùng thư mục với MalBehavD-V1-dataset.csv, hoặc sửa CSV_PATH bên dưới)

Kết quả:
  - In thống kê để biết dữ liệu dùng được tới đâu
  - malbehavd_clean.json   : dữ liệu đã làm sạch, nạp thẳng vào notebook
  - malware_hashes.txt     : danh sách sha256 của mẫu ác ý -> tra họ trên MalwareBazaar
"""
import csv, json, os, re, hashlib
from collections import Counter

CSV_PATH = r'C:\Users\doan\Downloads\MalBehavD-V1-dataset.csv'
if not os.path.exists(CSV_PATH):
    CSV_PATH = 'MalBehavD-V1-dataset.csv'

csv.field_size_limit(10**9)

# ---------------------------------------------------------------- 1. Read
rows = []
with open(CSV_PATH, encoding='utf-8', errors='ignore', newline='') as fh:
    r = csv.reader(fh)
    header = next(r)
    for row in r:
        if len(row) < 3:
            continue
        rows.append(row)

print('=' * 62)
print('1. ĐỌC DỮ LIỆU')
print('=' * 62)
print('Số cột      :', len(header))
print('Số mẫu      :', len(rows))

sha_i, lab_i = 0, 1
sequences, labels, hashes = [], [], []
for row in rows:
    seq = [t.strip() for t in row[2:] if t and t.strip() and t.strip().lower() != 'nan']
    if not seq:
        continue
    sequences.append(seq)
    labels.append(str(row[lab_i]).strip())
    hashes.append(str(row[sha_i]).strip())

print('Mẫu hợp lệ  :', len(sequences))
print('Phân bố nhãn:', dict(Counter(labels)))

# ----------------------------------------------------------- 2. Duplicates
print()
print('=' * 62)
print('2. KIỂM TRÙNG LẶP (chống rò rỉ dữ liệu)')
print('=' * 62)
seen, keep = set(), []
for i, s in enumerate(sequences):
    h = hashlib.md5(' '.join(s).encode()).hexdigest()
    if h not in seen:
        seen.add(h)
        keep.append(i)
print('Trùng chuỗi hệt nhau :', len(sequences) - len(keep), '-> đã loại')
print('Trùng sha256         :', len(hashes) - len(set(hashes)))
sequences = [sequences[i] for i in keep]
labels    = [labels[i]    for i in keep]
hashes    = [hashes[i]    for i in keep]
print('Còn lại              :', len(sequences), '|', dict(Counter(labels)))

# ---------------------------------------------------------------- 3. Length
print()
print('=' * 62)
print('3. ĐỘ DÀI CHUỖI')
print('=' * 62)
L = sorted(len(s) for s in sequences)
def pct(p): return L[min(len(L) - 1, int(len(L) * p))]
print('min %d | p25 %d | trung vị %d | p75 %d | max %d'
      % (L[0], pct(.25), pct(.5), pct(.75), L[-1]))
print('trung bình: %.1f' % (sum(L) / len(L)))
for lab in sorted(set(labels)):
    sub = sorted(len(s) for s, l in zip(sequences, labels) if l == lab)
    print('  nhãn %s: trung vị %d, max %d' % (lab, sub[len(sub)//2], sub[-1]))

# ------------------------------------------------------------ 4. Vocabulary
print()
print('=' * 62)
print('4. TỪ VỰNG API')
print('=' * 62)
cnt = Counter(t for s in sequences for t in s)
print('Số API khác nhau:', len(cnt))
print('20 API phổ biến nhất:')
for name, c in cnt.most_common(20):
    print('   %-34s %d' % (name, c))
has_args = sum(1 for k in cnt if ':' in k)
print('API có kèm argument (dạng "ten:thamso"):', has_args)
if has_args == 0:
    print('  -> Chuỗi CHỈ CÓ TÊN API, không có argument.')
    print('     Theo Abbasi (2023), hàm mã hoá thường bị giấu trong argument')
    print('     của LdrGetProcedureAddress => sẽ KHÔNG bắt được hoạt động mã hoá.')
    print('     Vì vậy dùng khái niệm "thao tác gây hại trên tệp" thay cho "mã hoá".')

# ------------------------------------------------------ 5. Damaging operations
print()
print('=' * 62)
print('5. THAO TÁC GÂY HẠI (cho phần ứng phó / 대응)')
print('=' * 62)
PATTERNS = {
    'ghi tệp':        r'(WriteFile|NtWriteFile|SetFilePointer|SetEndOfFile|SetInformationFile)',
    'tạo/mở tệp':     r'(CreateFile|NtCreateFile|NtOpenFile)',
    'xoá/đổi tên':    r'(DeleteFile|NtDeleteFile|MoveFile|NtSetInformationFile|CopyFile)',
    'mã hoá':         r'(Crypt|Encrypt|BCrypt|CryptEncrypt|CryptGenKey|CryptImportKey)',
    'registry ghi':   r'(RegSetValue|NtSetValueKey|RegCreateKey|NtCreateKey)',
}
matched = {}
for name, pat in PATTERNS.items():
    ids = {k for k in cnt if re.search(pat, k, re.I)}
    matched[name] = ids
    tot = sum(cnt[k] for k in ids)
    print('%-14s : %2d loại API, %6d lần xuất hiện' % (name, len(ids), tot))
    if ids:
        print('                 ' + ', '.join(sorted(ids)[:6]))

HARMFUL = set()
for name in ('ghi tệp', 'xoá/đổi tên', 'mã hoá'):
    HARMFUL |= matched[name]
print()
print('=> Tập "thao tác gây hại" dùng cho response:', len(HARMFUL), 'loại API')
per = [sum(1 for t in s if t in HARMFUL) for s in sequences]
print('   Số thao tác gây hại / mẫu: trung bình %.2f | trung vị %d | max %d'
      % (sum(per)/len(per), sorted(per)[len(per)//2], max(per)))
nz = sum(1 for v in per if v > 0)
print('   Mẫu có ít nhất 1 thao tác gây hại: %d / %d (%.1f%%)'
      % (nz, len(per), 100*nz/len(per)))
for lab in sorted(set(labels)):
    sub = [v for v, l in zip(per, labels) if l == lab]
    print('     nhãn %s: trung bình %.2f' % (lab, sum(sub)/len(sub)))

if sum(per)/len(per) < 3:
    print()
    print('   [CẢNH BÁO] Quá ít thao tác gây hại -> phần response sẽ không đo được')
    print('   nhiều. Cân nhắc mở rộng định nghĩa (thêm "tạo/mở tệp") hoặc')
    print('   trình bày chỉ số theo "file-related operations".')

# ---------------------------------------------------------------- 6. Export
print()
print('=' * 62)
print('6. XUẤT FILE')
print('=' * 62)
json.dump({'sequences': sequences, 'labels': labels, 'hashes': hashes},
          open('malbehavd_clean.json', 'w'), ensure_ascii=False)
print('malbehavd_clean.json  <- nạp vào notebook')

mal = sorted({h for h, l in zip(hashes, labels) if l not in ('0', 'benign', 'goodware')})
with open('malware_hashes.txt', 'w') as f:
    f.write('\n'.join(mal))
print('malware_hashes.txt    <-', len(mal), 'hash để tra họ trên MalwareBazaar')

print()
print('Bước tiếp: gửi toàn bộ kết quả in ra này cho Claude.')
