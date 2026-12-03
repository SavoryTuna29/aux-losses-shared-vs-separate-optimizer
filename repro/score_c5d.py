"""C5d scorer (skills/PREREG_r11_c5d.md): eval_c5.score's rules, unchanged, applied to the 2 C5c arms vs the C5 `none` arm (same Kaggle code
path, T4, bit-identical determinism). Exits non-zero unless both arms have 10 seeds.
  python score_c5b.py runs/r11/c5/arms_b   (that folder holds none/ copied from runs/r11/c5/arms plus the 8 arm folders)"""
import sys
sys.dont_write_bytecode = True
import eval_c5 as E
E.FROZEN = ["none", "jepa_w10", "jepa_w100"]
if __name__ == "__main__":
    E.score(sys.argv[1])
