"""Outfit atlas: named cells (u0,v0,u1,v1), v down."""
S = 2048
CELL = dict(jbody=(0, 0, .5, .40), sleeve=(.5, 0, 1, .40), lining=(0, .40, .25, .55), hood=(.25, .40, .5, .55), crop=(.5, .40, .875, .65), shorts=(0, .55, .5, .80),
            shoe=(0, .80, .25, 1), sole=(.25, .80, .5, .86), tongue=(.25, .86, .375, 1), sock=(.375, .86, .5, 1), cap=(.5, .65, .875, .90), brim=(.5, .90, .75, 1), strap=(.75, .90, 1, .94), band=(.75, .94, 1, 1),
            spoke=(.875, .65, 1, .775), pad=(.875, .775, 1, .90), sol=(.875, .40, 1, .65))
SOL = ['black', 'dark', 'metal', 'metald', 'purple', 'lav', 'white', 'violet', 'glow', 'gold', 'bandage', 'grey', 'steel', 'red', 'plum', 'ink']
def uv(c, u, v, m=2 / S):
    import numpy as np
    a, b, x, y = CELL[c]; return np.stack(np.broadcast_arrays(a + m + (x - a - 2 * m) * np.clip(u, 0, 1), b + m + (y - b - 2 * m) * np.clip(v, 0, 1)), -1)
def sol(n):
    i = SOL.index(n); return uv('sol', (i % 4 + .5) / 4, (i // 4 + .5) / 4)
