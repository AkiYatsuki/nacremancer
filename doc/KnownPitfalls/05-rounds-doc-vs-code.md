# 5. `SESSION.md` says "3 rounds" but the code keeps ~6

`SESSION.md` lists out: "get context by 3 rounds". The code keeps up to
`HIGH_WATER_MESSAGES = 18` messages (~9 user turns) and trims back to `12`
(~6 rounds). The doc/interface contract and the implementation already disagree;
decide the actual contract before building memory on top of it.
