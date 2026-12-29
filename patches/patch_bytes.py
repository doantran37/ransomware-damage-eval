#!/usr/bin/env python3
"""
patch_bytes.py -- vá extract_ext3.py để xuất thêm ba mảng thiệt hại.

VẤN ĐỀ. Thước đo E hiện tại là:

    hi = bc((ent > HI))          # ĐẾM SỐ LỆNH GHI entropy cao
    dmg = cumsum(hi) * 4096

Nó đếm *lệnh ghi*, không đếm *byte*. Nếu nền tảng Celeron chia cùng một lượng
I/O thành nhiều lệnh nhỏ hơn thì E tăng mà lượng dữ liệu bị mã hóa không đổi.
Đúng chỗ đó là kết quả nổi bật nhất của bài (13,9 -> 162,4 MB, 12 lần), nên
đây là biến gây nhiễu PHẢI loại bỏ trước khi nộp.

BẢN VÁ thêm ba mảng, không đụng tới X nên KHÔNG phải huấn luyện lại:

    Db  = tổng size THẬT của các lệnh ghi có entropy > HI   -> E tính bằng byte
    Dn  = số lệnh ghi (mọi mức entropy)                      -> kiểm tra nhiễu
    Ds  = tổng size của mọi lệnh ghi                         -> kiểm tra nhiễu

Dn và Ds cho phép tính trực tiếp số lệnh trên mỗi megabyte của từng nhóm phần
cứng. Nếu i3 và Celeron cho cùng tỉ số thì biến gây nhiễu bị loại; nếu khác thì
E theo lệnh ghi không dùng được và phải chuyển hẳn sang Db.

    python patch_bytes.py            # vá tại chỗ, có sao lưu
    python extract_ext3.py           # trích xuất lại (một lượt)
"""

import io, re, shutil, sys

SRC = "extract_ext3.py"
BAK = "extract_ext3.py.bak_bytes"


def main():
    s = io.open(SRC, encoding="utf8").read()
    if "hib" in s:
        print("CO VE DA VA ROI (tim thay 'hib'). Dung lai de khong va hai lan.")
        return 1
    shutil.copy(SRC, BAK)
    n = 0

    # --- 1. blk_write tra ve them ba mang -------------------------------
    a = "    F=np.zeros((T,10),np.float32); hi=np.zeros(T,np.float32)\n" \
        "    if d is None: return F,hi"
    b = ("    F=np.zeros((T,10),np.float32); hi=np.zeros(T,np.float32)\n"
         "    hib=np.zeros(T,np.float32); nop=np.zeros(T,np.float32)\n"
         "    tsz=np.zeros(T,np.float32)\n"
         "    if d is None: return F,hi,hib,nop,tsz")
    assert s.count(a) == 1, "khong khop khoi khoi tao blk_write"
    s = s.replace(a, b); n += 1

    a = "    w,m=wins(d,t0,T)\n    if not len(w): return F,hi"
    b = "    w,m=wins(d,t0,T)\n    if not len(w): return F,hi,hib,nop,tsz"
    assert s.count(a) == 1, "khong khop nhanh rong blk_write"
    s = s.replace(a, b); n += 1

    a = ("    hi=bc((ent>HI).astype(float)).astype(np.float32)\n"
         "    return F,hi")
    b = ("    hi=bc((ent>HI).astype(float)).astype(np.float32)\n"
         "    # ACTUAL bytes of high-entropy writes -- so that E is not\n"
         "    # anh huong boi viec mot I/O bi chia thanh nhieu lenh\n"
         "    hib=bc(sz*(ent>HI)).astype(np.float32)\n"
         "    nop=np.bincount(w,minlength=T)[:T].astype(np.float32)\n"
         "    tsz=bc(sz).astype(np.float32)\n"
         "    return F,hi,hib,nop,tsz")
    assert s.count(a) == 1, "khong khop cau return cua blk_write"
    s = s.replace(a, b); n += 1

    # --- 2. vong lap chinh ----------------------------------------------
    a = "X,Y,APP,GRP,DMG,RID,CO=[],[],[],[],[],[],[]"
    b = ("X,Y,APP,GRP,DMG,RID,CO=[],[],[],[],[],[],[]\n"
         "DMGB,NOP,TSZ=[],[],[]")
    assert s.count(a) == 1
    s = s.replace(a, b); n += 1

    a = "        Fw,hi=blk_write(aw,t0,T); Fm=blk_mw(mw,t0,T)"
    b = "        Fw,hi,hib,nop,tsz=blk_write(aw,t0,T); Fm=blk_mw(mw,t0,T)"
    assert s.count(a) == 1, "khong khop loi goi blk_write"
    s = s.replace(a, b); n += 1

    a = "        Y.append(lab); APP.append(app); GRP.append(grp); DMG.append(hi)"
    b = ("        Y.append(lab); APP.append(app); GRP.append(grp); DMG.append(hi)\n"
         "        DMGB.append(hib); NOP.append(nop); TSZ.append(tsz)")
    assert s.count(a) == 1
    s = s.replace(a, b); n += 1

    # --- 3. dem va luu ---------------------------------------------------
    a = ("Xp=np.zeros((len(X),TT,K),np.float32); "
         "Dp=np.zeros((len(X),TT),np.float32)")
    b = ("Xp=np.zeros((len(X),TT,K),np.float32); "
         "Dp=np.zeros((len(X),TT),np.float32)\n"
         "Dbp=np.zeros((len(X),TT),np.float32)\n"
         "Dnp=np.zeros((len(X),TT),np.float32)\n"
         "Dsp=np.zeros((len(X),TT),np.float32)")
    assert s.count(a) == 1
    s = s.replace(a, b); n += 1

    a = ("for i,(x,d) in enumerate(zip(X,DMG)): "
         "Xp[i,:len(x)]=x; Dp[i,:len(d)]=d")
    b = ("for i,(x,d) in enumerate(zip(X,DMG)): "
         "Xp[i,:len(x)]=x; Dp[i,:len(d)]=d\n"
         "for i,v in enumerate(DMGB): Dbp[i,:len(v)]=v\n"
         "for i,v in enumerate(NOP):  Dnp[i,:len(v)]=v\n"
         "for i,v in enumerate(TSZ):  Dsp[i,:len(v)]=v")
    assert s.count(a) == 1
    s = s.replace(a, b); n += 1

    a = "np.savez_compressed(OUT,X=Xp,D=Dp,"
    b = "np.savez_compressed(OUT,X=Xp,D=Dp,Db=Dbp,Dn=Dnp,Ds=Dsp,"
    assert s.count(a) == 1
    s = s.replace(a, b); n += 1

    io.open(SRC, "w", encoding="utf8").write(s)
    compile(s, SRC, "exec")
    print(f"va {n} cho, cu phap ok. Ban goc o {BAK}")
    print("\nBuoc tiep: python3 extract_ext3.py   (mot luot, khong phai train lai)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
