"""
Tra cứu họ malware từ sha256 qua MalwareBazaar (abuse.ch).
Mục đích: lọc ra tập RANSOMWARE và gán NHÃN HỌ cho MalBehavD-V1.

CHUẨN BỊ
  1. Đăng ký Auth-Key miễn phí: https://auth.abuse.ch/
  2. Dán key vào AUTH_KEY bên dưới
  3. pip install requests   (nếu chưa có:  py -m pip install requests)

CHẠY
  py lookup_families.py

Script có thể dừng giữa chừng và chạy lại — kết quả được lưu dần vào cache.
Chỉ tra CỨU METADATA, không tải mã độc.
"""
import os
import json, os, time, sys

AUTH_KEY = os.environ.get("ABUSECH_AUTH_KEY", "")

API = "https://mb-api.abuse.ch/api/v1/"
HASH_FILE = "malware_hashes.txt"
CACHE = "mb_cache.json"
OUT = "family_labels.json"
DELAY = 0.6          # giây giữa các lần gọi
SAVE_EVERY = 25

try:
    import requests
except ImportError:
    sys.exit("Thiếu thư viện requests. Chạy:  py -m pip install requests")

if AUTH_KEY.startswith("DAN_"):
    sys.exit("Chưa điền AUTH_KEY. Lấy key miễn phí tại https://auth.abuse.ch/ rồi dán vào script.")

if not os.path.exists(HASH_FILE):
    sys.exit("Không thấy %s. Chạy prepare_malbehavd.py trước." % HASH_FILE)

hashes = [h.strip() for h in open(HASH_FILE) if h.strip()]
print("Số hash cần tra:", len(hashes))

cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
print("Đã có trong cache:", len(cache))

todo = [h for h in hashes if h not in cache]
print("Còn phải tra:", len(todo))

sess = requests.Session()
sess.headers.update({"Auth-Key": AUTH_KEY})

def save():
    json.dump(cache, open(CACHE, "w"))

t0 = time.time()
for i, h in enumerate(todo, 1):
    try:
        r = sess.post(API, data={"query": "get_info", "hash": h}, timeout=30)
        j = r.json()
        if j.get("query_status") == "ok" and j.get("data"):
            d = j["data"][0]
            cache[h] = {
                "signature": d.get("signature"),
                "tags": d.get("tags") or [],
                "file_type": d.get("file_type"),
                "first_seen": d.get("first_seen"),
            }
        else:
            cache[h] = {"signature": None, "tags": [], "status": j.get("query_status")}
    except Exception as e:
        cache[h] = {"signature": None, "tags": [], "error": str(e)[:80]}

    if i % SAVE_EVERY == 0:
        save()
        el = time.time() - t0
        print("  %d/%d  (%.0fs, còn ~%.0fs)" % (i, len(todo), el, el / i * (len(todo) - i)))
    time.sleep(DELAY)

save()
print("Tra cứu xong.")

# ------------------------------------------------------------------ Analysis
from collections import Counter

RANSOM_HINT = ("ransom", "locker", "crypt")
KNOWN = {
    "lockbit", "ryuk", "revil", "sodinokibi", "conti", "maze", "phobos", "dharma",
    "cerber", "wannacry", "gandcrab", "darkside", "ragnarlocker", "medusalocker",
    "stop", "djvu", "teslacrypt", "cryptolocker", "locky", "petya", "notpetya",
    "blackcat", "alphv", "hive", "clop", "avaddon", "babuk", "makop", "snatch",
    "sodin", "netwalker", "egregor", "blackbasta", "royal", "akira", "monti",
    "azov", "buran", "cryakl", "globeimposter", "matrix", "nemty", "zeppelin",
}

def is_ransom(rec):
    sig = (rec.get("signature") or "").lower()
    tags = [str(t).lower() for t in rec.get("tags") or []]
    if sig in KNOWN:
        return True
    blob = sig + " " + " ".join(tags)
    return any(k in blob for k in RANSOM_HINT)

sigs = Counter()
ransom = {}
unknown = 0
for h in hashes:
    rec = cache.get(h) or {}
    sig = rec.get("signature")
    if not sig:
        unknown += 1
        continue
    sigs[sig] += 1
    if is_ransom(rec):
        ransom[h] = sig

print()
print("=" * 60)
print("KẾT QUẢ")
print("=" * 60)
print("Tổng hash        :", len(hashes))
print("MalwareBazaar biết:", len(hashes) - unknown)
print("Không rõ         :", unknown)
print()
print("20 họ phổ biến nhất (toàn bộ):")
for s, c in sigs.most_common(20):
    mark = "  <-- ransomware" if any(k in s.lower() for k in RANSOM_HINT) or s.lower() in KNOWN else ""
    print("   %-24s %4d%s" % (s, c, mark))

print()
print("MẪU RANSOMWARE nhận diện được:", len(ransom))
rf = Counter(ransom.values())
print("Số họ ransomware:", len(rf))
for s, c in rf.most_common():
    print("   %-24s %4d" % (s, c))

json.dump({"ransomware": ransom, "all_signatures": dict(sigs)}, open(OUT, "w"), ensure_ascii=False)
print()
print("Đã lưu:", OUT)

# ------------------------------------------------------------- Feasibility check
print()
print("=" * 60)
print("ĐÁNH GIÁ")
print("=" * 60)
n = len(ransom)
fam_ok = sum(1 for c in rf.values() if c >= 5)
if n >= 300 and fam_ok >= 5:
    print("TỐT: đủ mẫu và đủ họ -> chạy được đầy đủ RQ1-RQ5 (có family-disjoint).")
elif n >= 100:
    print("KHÁ: đủ cho RQ1-RQ4. Family-disjoint (RQ5) có thể yếu vì ít họ.")
    print("     -> cân nhắc gộp các họ hiếm, hoặc bổ sung MLRan khi có.")
else:
    print("ÍT: dưới 100 mẫu ransomware.")
    print("     -> Phương án: đặt bài toán 'malware vs benign' cho RQ1-RQ3,")
    print("        và dùng tập ransomware nhỏ này cho phân tích 대응 (RQ4) riêng.")
    print("        Ghi rõ trong Limitations.")
print()
print("Họ có >= 5 mẫu (dùng được cho family-disjoint):", fam_ok)
print()
print("Gửi toàn bộ kết quả này cho Claude để viết load_dataset().")
