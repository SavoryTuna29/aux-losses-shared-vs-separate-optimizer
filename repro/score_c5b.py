"""C5b scorer (skills/PREREG_r11_c5b.md): eval_c5.score's rules, unchanged, applied to the 8 C5b arms vs the C5 `none` arm (same Kaggle code
path, T4, bit-identical determinism). Exits non-zero unless all 8 arms have 10 seeds.
  python score_c5b.py runs/r11/c5/arms_b   (that folder holds none/ copied from runs/r11/c5/arms plus the 8 arm folders)"""
import sys
sys.dont_write_bytecode = True
import eval_c5 as E
E.FROZEN = ["none", "jepa_w03", "jepa_w1", "vic_w03", "vic_w1", "rew_w03", "rew_w1", "rssm_w03", "rssm_w1"]
if __name__ == "__main__":
    E.score(sys.argv[1])
