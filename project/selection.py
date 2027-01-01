# Manual corrections on top of the automatic choice (data/auto.json).
# Sample numbers are the red figures on work/view/review_*.png.
#
# SEL["а"] = [12, 15, 3, 40, 8, 22]      up to 6 alternates of a letter; figures: DIG12["3"] = [...], up to 12
# NEW["π"] = [...]                       symbols and Greek
# INI["н"] = [...]                       word-initial samples: nothing drawn before the letter
# SUPR["2"] = 310                        a real superscript figure
# PICK["("] = [... 17 numbers ...]       math brackets, one per height in brk.T; TXT["("] = [... 6 ...] for the text font
#
# Corrections of one sample (python3 pipeline/sample.py NUMBER shows its coordinates):
# TOUCH[405] = dict(add=[[(1.3, -17.5), (.8, -21.5), (2, -25.3)]], erase=[(x0, y0, x1, y1)])   add a stroke / erase a box
# ADD[88] = [[(3, 54), (19.5, 3)]]       two points: add a line; more points: redraw the character
# CROP[12] = 33                          drop everything right of 33;     BOT[12] = 9     drop everything 9 below the baseline
# CLOSE[12] = 1.6                        close gaps up to 1.6;            CRUMB[12] = 9   drop pieces smaller than 9
# MAIN.add(12)                           keep the largest piece only;     NOBR.add(12)    do not bridge gaps
# TRIM.add(12)                           cut off the strokes to the neighbours;  KEEP.add(12)  leave them in a sample from a word
# SHEAR[12] = -.17                       change the slant;  SCALE[12] = 1.1  size;  FAT.add(12)  keep the stroke width
