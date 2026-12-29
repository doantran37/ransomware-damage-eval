"""
Tra nhãn họ / loại mã độc từ sha256 qua VirusTotal API v3.
Dùng khi MalwareBazaar không phủ được (mẫu MalBehavD-V1 vốn lấy từ VirusTotal).

CHUẨN BỊ
  1. Đăng ký miễn phí: https://www.virustotal.com/gui/join-us
  2. Vào avatar góc phải -> API key -> copy
  3. Dán vào VT_KEY bên dưới

GIỚI HẠN API MIỄN PHÍ: 4 truy vấn/phút, 500/ngày
  -> 474 hash mất khoảng 2 tiếng. Script chạy nền được, có lưu cache,
     dừng giữa chừng rồi chạy lại vẫn tiếp tục từ chỗ cũ.

CHẠY
  py lookup_virustotal.py

Chỉ tra METADATA, không tải mã độc.
"""
import json, os, time, sys

VT_KEY = os.environ.get("VT_API_KEY", "DAN_YOUR_KEY_HERE")

API = "https://www.virustotal.com/api/v3/files/"
HASH_FILE = "malware_hashes.txt"
CACHE = "vt_cache.json"
OUT = "family_labels.json"
DELAY = 15.5          # 4 truy vấn/phút -> 15s. Để 15.5 cho an toàn.
SAVE_EVERY = 5

try:
    import requests
except ImportError:
    sys.exit("Thiếu requests. Chạy:  py -m pip install requests")

if VT_KEY.startswith("DAN_"):
    sys.exit("Chưa điền VT_KEY. Lấy key tại https://www.virustotal.com/gui/join-us")

if not os.path.exists(HASH_FILE):
    sys.exit("Không thấy %s. Chạy prepare_malbehavd.py trước." % HASH_FILE)

hashes = [h.strip() for h in open(HASH_FILE) if h.strip()]
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
todo = [h for h in hashes if h not in cache]

print("Tổng hash:", len(hashes), "| đã có:", len(cache), "| còn:", len(todo))
if todo:
    print("Ước tính thời gian: %.0f phút" % (len(todo) * DELAY / 60))
    print("(có thể Ctrl+C dừng bất cứ lúc nào, chạy lại sẽ tiếp tục)\n")

sess = requests.Session()
sess.headers.update({"x-apikey": VT_KEY, "accept": "application/json"})

def save():
    json.dump(cache, open(CACHE, "w"))

t0 = time.time()
for i, h in enumerate(todo, 1):
    ok = False
    for attempt in range(3):
        try:
            r = sess.get(API + h, timeout=40)
            if r.status_code == 200:
                a = r.json().get("data", {}).get("attributes", {})
                ptc = a.get("popular_threat_classification") or {}
                cats = [c.get("value") for c in (ptc.get("popular_threat_category") or [])]
                names = [n.get("value") for n in (ptc.get("popular_threat_name") or [])]
                cache[h] = {
                    "label": ptc.get("suggested_threat_label"),
                    "categories": cats,
                    "names": names,
                    "first_seen": a.get("first_submission_date"),
                    "malicious": (a.get("last_analysis_stats") or {}).get("malicious"),
                }
                ok = True
            elif r.status_code == 404:
                cache[h] = {"label": None, "categories": [], "names": [], "status": "not_found"}
                ok = True
            elif r.status_code == 429:
                print("   [rate limit] chờ 60s...")
                time.sleep(60)
                continue
            else:
                cache[h] = {"label": None, "categories": [], "names": [], "status": "http_%d" % r.status_code}
                ok = True
        except Exception as e:
            print("   [lỗi] %s -> thử lại" % str(e)[:60])
            time.sleep(10)
        if ok:
            break
    if not ok:
        cache[h] = {"label": None, "categories": [], "names": [], "status": "failed"}

    if i % SAVE_EVERY == 0:
        save()
        el = time.time() - t0
        print("  %d/%d  (%.0f phút trôi qua, còn ~%.0f phút)"
              % (i, len(todo), el / 60, el / i * (len(todo) - i) / 60))
    time.sleep(DELAY)

save()
print("\nTra cứu xong.")

# ---------------------------------------------------------------- Analysis
from collections import Counter

def is_ransom(rec):
    blob = " ".join([str(rec.get("label") or "")] +
                    [str(x) for x in (rec.get("categories") or [])] +
                    [str(x) for x in (rec.get("names") or [])]).lower()
    return ("ransom" in blob) or ("crypt" in blob and "locker" in blob) or ("locker" in blob)

def fam_of(rec):
    ns = rec.get("names") or []
    if ns:
        return ns[0]
    lab = rec.get("label") or ""
    return lab.split(".")[-1].split("/")[0] if lab else "unknown"

cats = Counter(); labels_c = Counter(); ransom = {}; first_seen = {}
unknown = 0
for h in hashes:
    rec = cache.get(h) or {}
    if not rec.get("label") and not rec.get("categories"):
        unknown += 1
        continue
    for c in rec.get("categories") or []:
        cats[c] += 1
    if rec.get("label"):
        labels_c[rec["label"]] += 1
    if rec.get("first_seen"):
        first_seen[h] = rec["first_seen"]
    if is_ransom(rec):
        ransom[h] = fam_of(rec)

print("=" * 60)
print("KẾT QUẢ")
print("=" * 60)
print("Tổng hash    :", len(hashes))
print("VirusTotal biết:", len(hashes) - unknown)
print("Không rõ     :", unknown)
print()
print("Phân loại (popular_threat_category):")
for c, n in cats.most_common(15):
    mark = "   <-- ransomware" if "ransom" in c.lower() else ""
    print("   %-22s %4d%s" % (c, n, mark))
print()
print("15 nhãn phổ biến nhất:")
for l, n in labels_c.most_common(15):
    print("   %-34s %4d" % (l, n))

rf = Counter(ransom.values())
print()
print("MẪU RANSOMWARE:", len(ransom), "| số họ:", len(rf))
for s, c in rf.most_common():
    print("   %-22s %4d" % (s, c))

json.dump({"ransomware": ransom, "first_seen": first_seen,
           "categories": dict(cats), "labels": dict(labels_c)},
          open(OUT, "w"), ensure_ascii=False)
print("\nĐã lưu:", OUT)

# ---------------------------------------------------------------- Assessment
print()
print("=" * 60)
print("ĐÁNH GIÁ")
print("=" * 60)
n = len(ransom); fam_ok = sum(1 for c in rf.values() if c >= 5)
print("Mẫu ransomware:", n, "| họ có >=5 mẫu:", fam_ok)
if n >= 200 and fam_ok >= 5:
    print("TỐT: chạy được đầy đủ RQ1-RQ5 kể cả family-disjoint.")
elif n >= 80:
    print("KHÁ: đủ cho RQ1-RQ4. RQ5 yếu -> gộp họ hiếm hoặc chờ MLRan.")
else:
    print("ÍT: đặt bài toán 'malware vs benign' cho RQ1-RQ3,")
    print("    dùng tập ransomware nhỏ riêng cho RQ4, ghi rõ Limitations.")
print()
print("Có %d mẫu kèm mốc thời gian -> dùng được cho temporal split (TESSERACT C1)."
      % len(first_seen))
print("\nGửi kết quả này cho Claude.")
