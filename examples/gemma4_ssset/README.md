# Salem-Spencer sets

[All three problems](../../README.md#construction-results) · [Witness files](witnesses/) · [Checksums](witnesses/SHA256SUMS) · [Gemma 4 example](#gemma-4-example)

## Construction results

For each of **672 cardinalities** $k$, the linked JSON gives $k$ distinct integers with no nonconstant three-term arithmetic progression. The objective is to minimize the inclusive width $n = \max(A) - \min(A) + 1$. **Smaller is better.** Each set has been translated to start at 1 and end at $n$. For example, [886 integers fit in width 20,303](witnesses/k886.json), saving 1,485 positions over the recorded width of 21,788.

**Earlier** is the width in the project's comparison at the time of the finding. It can include deductions from published counts. For background see [the nonaveraging-set tables](https://www.math.uni.wroc.pl/~jwr/non-ave/) and [OEIS A065825](https://oeis.org/A065825). These witnesses give attainable widths. They do not prove minimality or current priority.

### Verify a witness

Run this from the solver checkout with the [paired packages installed](../../docs/inference.md#install-both-packages). Change the filename to check another cardinality.

```bash
python - <<'PY'
import json
from pathlib import Path
from extremal.problems.salem_spencer.verifier import verify

record = json.loads(Path('examples/gemma4_ssset/witnesses/k886.json').read_text())
a, k, n = record['A'], record['k'], record['n']
assert min(a) == 1 and max(a) == n and len(a) == k
assert verify(a, n)[:2] == (True, k)
print(k, n)
PY
```

[81-199](#sizes-81-199) · [200-299](#sizes-200-299) · [321-399](#sizes-321-399) · [400-484](#sizes-400-484) · [506-599](#sizes-506-599) · [600-699](#sizes-600-699) · [700-799](#sizes-700-799) · [800-899](#sizes-800-899) · [900-984](#sizes-900-984) · [1009-1024](#sizes-1009-1024)

### Sizes 81-199

| Set size | Earlier width | This work and witness | Positions saved |
| ---: | ---: | ---: | ---: |
| 81 | 549 | [543](witnesses/k81.json) | 6 |
| 82 | 567 | [551](witnesses/k82.json) | 16 |
| 97 | 736 | [722](witnesses/k97.json) | 14 |
| 98 | 742 | [740](witnesses/k98.json) | 2 |
| 99 | 760 | [748](witnesses/k99.json) | 12 |
| 100 | 762 | [760](witnesses/k100.json) | 2 |
| 103 | 783 | [777](witnesses/k103.json) | 6 |
| 107 | 807 | [804](witnesses/k107.json) | 3 |
| 109 | 833 | [823](witnesses/k109.json) | 10 |
| 110 | 841 | [835](witnesses/k110.json) | 6 |
| 111 | 853 | [841](witnesses/k111.json) | 12 |
| 128 | 1,092 | [1,085](witnesses/k128.json) | 7 |
| 129 | 1,111 | [1,088](witnesses/k129.json) | 23 |
| 130 | 1,113 | [1,095](witnesses/k130.json) | 18 |
| 131 | 1,118 | [1,102](witnesses/k131.json) | 16 |
| 132 | 1,130 | [1,125](witnesses/k132.json) | 5 |
| 133 | 1,141 | [1,128](witnesses/k133.json) | 13 |
| 134 | 1,146 | [1,135](witnesses/k134.json) | 11 |
| 135 | 1,151 | [1,145](witnesses/k135.json) | 6 |
| 136 | 1,158 | [1,151](witnesses/k136.json) | 7 |
| 137 | 1,178 | [1,158](witnesses/k137.json) | 20 |
| 138 | 1,183 | [1,161](witnesses/k138.json) | 22 |
| 139 | 1,186 | [1,168](witnesses/k139.json) | 18 |
| 140 | 1,191 | [1,175](witnesses/k140.json) | 16 |
| 161 | 1,410 | [1,368](witnesses/k161.json) | 42 |
| 162 | 1,601 | [1,376](witnesses/k162.json) | 225 |
| 163 | 1,613 | [1,548](witnesses/k163.json) | 65 |
| 164 | 1,618 | [1,550](witnesses/k164.json) | 68 |
| 165 | 1,690 | [1,674](witnesses/k165.json) | 16 |
| 166 | 1,697 | [1,683](witnesses/k166.json) | 14 |
| 169 | 1,777 | [1,771](witnesses/k169.json) | 6 |
| 171 | 1,794 | [1,793](witnesses/k171.json) | 1 |
| 185 | 1,992 | [1,978](witnesses/k185.json) | 14 |
| 186 | 1,995 | [1,982](witnesses/k186.json) | 13 |
| 187 | 2,001 | [1,991](witnesses/k187.json) | 10 |
| 188 | 2,002 | [1,996](witnesses/k188.json) | 6 |
| 189 | 2,008 | [2,005](witnesses/k189.json) | 3 |
| 190 | 2,021 | [2,010](witnesses/k190.json) | 11 |
| 191 | 2,027 | [2,021](witnesses/k191.json) | 6 |
| 192 | 2,041 | [2,026](witnesses/k192.json) | 15 |
| 193 | 2,074 | [2,039](witnesses/k193.json) | 35 |
| 194 | 2,141 | [2,042](witnesses/k194.json) | 99 |
| 195 | 2,178 | [2,068](witnesses/k195.json) | 110 |
| 196 | 2,179 | [2,081](witnesses/k196.json) | 98 |
| 197 | 2,220 | [2,099](witnesses/k197.json) | 121 |
| 198 | 2,227 | [2,120](witnesses/k198.json) | 107 |
| 199 | 2,249 | [2,138](witnesses/k199.json) | 111 |

### Sizes 200-299

| Set size | Earlier width | This work and witness | Positions saved |
| ---: | ---: | ---: | ---: |
| 200 | 2,261 | [2,156](witnesses/k200.json) | 105 |
| 201 | 2,274 | [2,191](witnesses/k201.json) | 83 |
| 202 | 2,280 | [2,198](witnesses/k202.json) | 82 |
| 203 | 2,294 | [2,242](witnesses/k203.json) | 52 |
| 204 | 2,297 | [2,295](witnesses/k204.json) | 2 |
| 213 | 2,403 | [2,394](witnesses/k213.json) | 9 |
| 214 | 2,410 | [2,405](witnesses/k214.json) | 5 |
| 215 | 2,422 | [2,413](witnesses/k215.json) | 9 |
| 216 | 2,424 | [2,418](witnesses/k216.json) | 6 |
| 217 | 2,442 | [2,427](witnesses/k217.json) | 15 |
| 218 | 2,444 | [2,437](witnesses/k218.json) | 7 |
| 219 | 2,450 | [2,442](witnesses/k219.json) | 8 |
| 220 | 2,456 | [2,444](witnesses/k220.json) | 12 |
| 221 | 2,466 | [2,449](witnesses/k221.json) | 17 |
| 222 | 2,468 | [2,451](witnesses/k222.json) | 17 |
| 223 | 2,473 | [2,457](witnesses/k223.json) | 16 |
| 224 | 2,479 | [2,468](witnesses/k224.json) | 11 |
| 225 | 2,491 | [2,473](witnesses/k225.json) | 18 |
| 226 | 2,492 | [2,479](witnesses/k226.json) | 13 |
| 227 | 2,497 | [2,491](witnesses/k227.json) | 6 |
| 228 | 2,502 | [2,492](witnesses/k228.json) | 10 |
| 229 | 2,631 | [2,497](witnesses/k229.json) | 134 |
| 230 | 2,651 | [2,502](witnesses/k230.json) | 149 |
| 231 | 2,654 | [2,627](witnesses/k231.json) | 27 |
| 232 | 2,659 | [2,654](witnesses/k232.json) | 5 |
| 233 | 2,673 | [2,667](witnesses/k233.json) | 6 |
| 253 | 3,122 | [3,049](witnesses/k253.json) | 73 |
| 254 | 3,151 | [3,052](witnesses/k254.json) | 99 |
| 255 | 3,163 | [3,059](witnesses/k255.json) | 104 |
| 256 | 3,172 | [3,066](witnesses/k256.json) | 106 |
| 257 | 3,183 | [3,130](witnesses/k257.json) | 53 |
| 258 | 3,198 | [3,162](witnesses/k258.json) | 36 |
| 259 | 3,239 | [3,172](witnesses/k259.json) | 67 |
| 260 | 3,248 | [3,178](witnesses/k260.json) | 70 |
| 261 | 3,261 | [3,183](witnesses/k261.json) | 78 |
| 262 | 3,273 | [3,188](witnesses/k262.json) | 85 |
| 263 | 3,291 | [3,195](witnesses/k263.json) | 96 |
| 264 | 3,308 | [3,198](witnesses/k264.json) | 110 |
| 265 | 3,317 | [3,205](witnesses/k265.json) | 112 |
| 266 | 3,322 | [3,267](witnesses/k266.json) | 55 |
| 267 | 3,327 | [3,311](witnesses/k267.json) | 16 |
| 268 | 3,334 | [3,318](witnesses/k268.json) | 16 |
| 269 | 3,341 | [3,324](witnesses/k269.json) | 17 |
| 270 | 3,348 | [3,329](witnesses/k270.json) | 19 |
| 271 | 3,367 | [3,334](witnesses/k271.json) | 33 |
| 272 | 3,369 | [3,341](witnesses/k272.json) | 28 |
| 273 | 3,374 | [3,344](witnesses/k273.json) | 30 |
| 274 | 3,382 | [3,351](witnesses/k274.json) | 31 |
| 275 | 3,384 | [3,358](witnesses/k275.json) | 26 |
| 276 | 3,391 | [3,381](witnesses/k276.json) | 10 |
| 277 | 3,400 | [3,384](witnesses/k277.json) | 16 |
| 278 | 3,402 | [3,391](witnesses/k278.json) | 11 |
| 279 | 3,407 | [3,402](witnesses/k279.json) | 5 |
| 280 | 3,414 | [3,407](witnesses/k280.json) | 7 |
| 281 | 3,489 | [3,414](witnesses/k281.json) | 75 |
| 282 | 3,498 | [3,415](witnesses/k282.json) | 83 |
| 283 | 3,515 | [3,417](witnesses/k283.json) | 98 |
| 284 | 3,527 | [3,424](witnesses/k284.json) | 103 |
| 285 | 3,543 | [3,431](witnesses/k285.json) | 112 |
| 286 | 3,552 | [3,495](witnesses/k286.json) | 57 |
| 287 | 3,590 | [3,553](witnesses/k287.json) | 37 |
| 288 | 3,596 | [3,560](witnesses/k288.json) | 36 |
| 289 | 3,598 | [3,563](witnesses/k289.json) | 35 |
| 290 | 3,605 | [3,570](witnesses/k290.json) | 35 |
| 291 | 3,614 | [3,577](witnesses/k291.json) | 37 |
| 292 | 3,619 | [3,600](witnesses/k292.json) | 19 |
| 293 | 3,623 | [3,603](witnesses/k293.json) | 20 |
| 294 | 3,628 | [3,610](witnesses/k294.json) | 18 |
| 295 | 3,629 | [3,620](witnesses/k295.json) | 9 |
| 296 | 3,636 | [3,626](witnesses/k296.json) | 10 |
| 297 | 3,653 | [3,633](witnesses/k297.json) | 20 |
| 298 | 3,658 | [3,636](witnesses/k298.json) | 22 |
| 299 | 3,661 | [3,643](witnesses/k299.json) | 18 |

### Sizes 321-399

| Set size | Earlier width | This work and witness | Positions saved |
| ---: | ---: | ---: | ---: |
| 321 | 3,885 | [3,843](witnesses/k321.json) | 42 |
| 322 | 4,047 | [3,851](witnesses/k322.json) | 196 |
| 323 | 4,530 | [4,023](witnesses/k323.json) | 507 |
| 324 | 4,540 | [4,025](witnesses/k324.json) | 515 |
| 325 | 4,615 | [4,062](witnesses/k325.json) | 553 |
| 326 | 4,679 | [4,126](witnesses/k326.json) | 553 |
| 327 | 4,693 | [4,401](witnesses/k327.json) | 292 |
| 328 | 4,721 | [4,547](witnesses/k328.json) | 174 |
| 329 | 4,770 | [4,739](witnesses/k329.json) | 31 |
| 330 | 4,816 | [4,753](witnesses/k330.json) | 63 |
| 333 | 4,882 | [4,869](witnesses/k333.json) | 13 |
| 336 | 4,932 | [4,912](witnesses/k336.json) | 20 |
| 337 | 4,946 | [4,915](witnesses/k337.json) | 31 |
| 338 | 4,955 | [4,923](witnesses/k338.json) | 32 |
| 339 | 4,964 | [4,951](witnesses/k339.json) | 13 |
| 340 | 4,975 | [4,968](witnesses/k340.json) | 7 |
| 341 | 5,009 | [5,003](witnesses/k341.json) | 6 |
| 342 | 5,025 | [5,016](witnesses/k342.json) | 9 |
| 343 | 5,039 | [5,034](witnesses/k343.json) | 5 |
| 344 | 5,073 | [5,046](witnesses/k344.json) | 27 |
| 345 | 5,137 | [5,089](witnesses/k345.json) | 48 |
| 346 | 5,189 | [5,133](witnesses/k346.json) | 56 |
| 348 | 5,296 | [5,267](witnesses/k348.json) | 29 |
| 349 | 5,308 | [5,283](witnesses/k349.json) | 25 |
| 350 | 5,316 | [5,293](witnesses/k350.json) | 23 |
| 351 | 5,334 | [5,305](witnesses/k351.json) | 29 |
| 352 | 5,345 | [5,321](witnesses/k352.json) | 24 |
| 353 | 5,350 | [5,335](witnesses/k353.json) | 15 |
| 354 | 5,360 | [5,354](witnesses/k354.json) | 6 |
| 369 | 5,853 | [5,751](witnesses/k369.json) | 102 |
| 370 | 5,859 | [5,756](witnesses/k370.json) | 103 |
| 371 | 5,867 | [5,768](witnesses/k371.json) | 99 |
| 372 | 5,880 | [5,773](witnesses/k372.json) | 107 |
| 373 | 5,892 | [5,778](witnesses/k373.json) | 114 |
| 374 | 5,905 | [5,825](witnesses/k374.json) | 80 |
| 375 | 5,917 | [5,864](witnesses/k375.json) | 53 |
| 376 | 5,923 | [5,903](witnesses/k376.json) | 20 |
| 377 | 5,988 | [5,924](witnesses/k377.json) | 64 |
| 378 | 5,991 | [5,932](witnesses/k378.json) | 59 |
| 379 | 5,997 | [5,941](witnesses/k379.json) | 56 |
| 380 | 6,003 | [5,945](witnesses/k380.json) | 58 |
| 381 | 6,009 | [5,954](witnesses/k381.json) | 55 |
| 382 | 6,017 | [5,959](witnesses/k382.json) | 58 |
| 383 | 6,023 | [5,968](witnesses/k383.json) | 55 |
| 384 | 6,037 | [5,970](witnesses/k384.json) | 67 |
| 385 | 6,188 | [5,974](witnesses/k385.json) | 214 |
| 386 | 6,221 | [5,978](witnesses/k386.json) | 243 |
| 387 | 6,231 | [5,987](witnesses/k387.json) | 244 |
| 388 | 6,233 | [5,992](witnesses/k388.json) | 241 |
| 389 | 6,237 | [6,001](witnesses/k389.json) | 236 |
| 390 | 6,242 | [6,006](witnesses/k390.json) | 236 |
| 391 | 6,306 | [6,017](witnesses/k391.json) | 289 |
| 392 | 6,310 | [6,022](witnesses/k392.json) | 288 |
| 393 | 6,314 | [6,035](witnesses/k393.json) | 279 |
| 394 | 6,316 | [6,038](witnesses/k394.json) | 278 |
| 395 | 6,323 | [6,064](witnesses/k395.json) | 259 |
| 396 | 6,328 | [6,077](witnesses/k396.json) | 251 |
| 397 | 6,330 | [6,095](witnesses/k397.json) | 235 |
| 398 | 6,342 | [6,116](witnesses/k398.json) | 226 |
| 399 | 6,345 | [6,134](witnesses/k399.json) | 211 |

### Sizes 400-484

| Set size | Earlier width | This work and witness | Positions saved |
| ---: | ---: | ---: | ---: |
| 400 | 6,351 | [6,152](witnesses/k400.json) | 199 |
| 401 | 6,353 | [6,187](witnesses/k401.json) | 166 |
| 402 | 6,359 | [6,194](witnesses/k402.json) | 165 |
| 403 | 6,361 | [6,238](witnesses/k403.json) | 123 |
| 404 | 6,370 | [6,291](witnesses/k404.json) | 79 |
| 405 | 6,381 | [6,365](witnesses/k405.json) | 16 |
| 412 | 6,895 | [6,849](witnesses/k412.json) | 46 |
| 413 | 6,923 | [6,853](witnesses/k413.json) | 70 |
| 414 | 6,928 | [6,881](witnesses/k414.json) | 47 |
| 415 | 6,929 | [6,887](witnesses/k415.json) | 42 |
| 416 | 6,936 | [6,890](witnesses/k416.json) | 46 |
| 417 | 6,953 | [6,896](witnesses/k417.json) | 57 |
| 418 | 6,958 | [6,897](witnesses/k418.json) | 61 |
| 419 | 6,961 | [6,911](witnesses/k419.json) | 50 |
| 420 | 6,966 | [6,917](witnesses/k420.json) | 49 |
| 421 | 6,973 | [6,923](witnesses/k421.json) | 50 |
| 422 | 6,974 | [6,927](witnesses/k422.json) | 47 |
| 423 | 6,976 | [6,936](witnesses/k423.json) | 40 |
| 424 | 6,983 | [6,943](witnesses/k424.json) | 40 |
| 425 | 6,993 | [6,954](witnesses/k425.json) | 39 |
| 426 | 6,994 | [6,959](witnesses/k426.json) | 35 |
| 427 | 6,999 | [6,966](witnesses/k427.json) | 33 |
| 428 | 7,006 | [6,973](witnesses/k428.json) | 33 |
| 429 | 7,008 | [6,976](witnesses/k429.json) | 32 |
| 430 | 7,009 | [6,983](witnesses/k430.json) | 26 |
| 431 | 7,016 | [6,994](witnesses/k431.json) | 22 |
| 432 | 7,023 | [6,999](witnesses/k432.json) | 24 |
| 433 | 7,040 | [7,006](witnesses/k433.json) | 34 |
| 434 | 7,044 | [7,009](witnesses/k434.json) | 35 |
| 435 | 7,054 | [7,016](witnesses/k435.json) | 38 |
| 436 | 7,057 | [7,023](witnesses/k436.json) | 34 |
| 437 | 7,062 | [7,052](witnesses/k437.json) | 10 |
| 438 | 7,070 | [7,057](witnesses/k438.json) | 13 |
| 439 | 7,075 | [7,062](witnesses/k439.json) | 13 |
| 440 | 7,080 | [7,070](witnesses/k440.json) | 10 |
| 441 | 7,218 | [7,075](witnesses/k441.json) | 143 |
| 442 | 7,337 | [7,103](witnesses/k442.json) | 234 |
| 443 | 7,342 | [7,123](witnesses/k443.json) | 219 |
| 444 | 7,354 | [7,127](witnesses/k444.json) | 227 |
| 445 | 7,356 | [7,138](witnesses/k445.json) | 218 |
| 446 | 7,358 | [7,147](witnesses/k446.json) | 211 |
| 447 | 7,364 | [7,154](witnesses/k447.json) | 210 |
| 448 | 7,370 | [7,157](witnesses/k448.json) | 213 |
| 449 | 7,380 | [7,177](witnesses/k449.json) | 203 |
| 450 | 7,382 | [7,196](witnesses/k450.json) | 186 |
| 451 | 7,387 | [7,216](witnesses/k451.json) | 171 |
| 452 | 7,393 | [7,235](witnesses/k452.json) | 158 |
| 453 | 7,405 | [7,380](witnesses/k453.json) | 25 |
| 454 | 7,406 | [7,382](witnesses/k454.json) | 24 |
| 455 | 7,411 | [7,387](witnesses/k455.json) | 24 |
| 456 | 7,416 | [7,393](witnesses/k456.json) | 23 |
| 457 | 7,763 | [7,405](witnesses/k457.json) | 358 |
| 458 | 7,777 | [7,406](witnesses/k458.json) | 371 |
| 459 | 7,778 | [7,411](witnesses/k459.json) | 367 |
| 460 | 7,818 | [7,416](witnesses/k460.json) | 402 |
| 461 | 7,825 | [7,632](witnesses/k461.json) | 193 |
| 462 | 7,842 | [7,671](witnesses/k462.json) | 171 |
| 463 | 7,850 | [7,729](witnesses/k463.json) | 121 |
| 464 | 7,855 | [7,768](witnesses/k464.json) | 87 |
| 465 | 7,864 | [7,838](witnesses/k465.json) | 26 |
| 466 | 7,876 | [7,847](witnesses/k466.json) | 29 |
| 467 | 7,884 | [7,856](witnesses/k467.json) | 28 |
| 468 | 7,900 | [7,876](witnesses/k468.json) | 24 |
| 469 | 7,905 | [7,882](witnesses/k469.json) | 23 |
| 470 | 7,925 | [7,887](witnesses/k470.json) | 38 |
| 471 | 7,928 | [7,900](witnesses/k471.json) | 28 |
| 472 | 7,933 | [7,905](witnesses/k472.json) | 28 |
| 473 | 7,950 | [7,920](witnesses/k473.json) | 30 |
| 474 | 7,965 | [7,925](witnesses/k474.json) | 40 |
| 475 | 7,976 | [7,947](witnesses/k475.json) | 29 |
| 476 | 7,979 | [7,956](witnesses/k476.json) | 23 |
| 477 | 7,984 | [7,964](witnesses/k477.json) | 20 |
| 478 | 8,017 | [7,979](witnesses/k478.json) | 38 |
| 479 | 8,027 | [7,984](witnesses/k479.json) | 43 |
| 480 | 8,101 | [8,017](witnesses/k480.json) | 84 |
| 481 | 8,109 | [8,027](witnesses/k481.json) | 82 |
| 482 | 8,116 | [8,098](witnesses/k482.json) | 18 |
| 483 | 8,122 | [8,116](witnesses/k483.json) | 6 |
| 484 | 8,127 | [8,121](witnesses/k484.json) | 6 |

### Sizes 506-599

| Set size | Earlier width | This work and witness | Positions saved |
| ---: | ---: | ---: | ---: |
| 506 | 8,633 | [8,623](witnesses/k506.json) | 10 |
| 507 | 8,649 | [8,626](witnesses/k507.json) | 23 |
| 508 | 8,656 | [8,633](witnesses/k508.json) | 23 |
| 509 | 8,658 | [8,643](witnesses/k509.json) | 15 |
| 510 | 8,659 | [8,644](witnesses/k510.json) | 15 |
| 511 | 8,666 | [8,649](witnesses/k511.json) | 17 |
| 512 | 8,673 | [8,656](witnesses/k512.json) | 17 |
| 513 | 8,690 | [8,658](witnesses/k513.json) | 32 |
| 514 | 8,694 | [8,659](witnesses/k514.json) | 35 |
| 515 | 8,704 | [8,666](witnesses/k515.json) | 38 |
| 516 | 8,707 | [8,673](witnesses/k516.json) | 34 |
| 517 | 8,712 | [8,702](witnesses/k517.json) | 10 |
| 518 | 8,720 | [8,709](witnesses/k518.json) | 11 |
| 519 | 8,725 | [8,720](witnesses/k519.json) | 5 |
| 520 | 8,730 | [8,725](witnesses/k520.json) | 5 |
| 521 | 9,469 | [8,730](witnesses/k521.json) | 739 |
| 522 | 9,491 | [8,769](witnesses/k522.json) | 722 |
| 523 | 9,511 | [8,775](witnesses/k523.json) | 736 |
| 524 | 9,521 | [8,791](witnesses/k524.json) | 730 |
| 525 | 9,532 | [8,803](witnesses/k525.json) | 729 |
| 526 | 9,541 | [8,805](witnesses/k526.json) | 736 |
| 527 | 9,555 | [8,827](witnesses/k527.json) | 728 |
| 528 | 9,568 | [8,846](witnesses/k528.json) | 722 |
| 529 | 9,577 | [8,866](witnesses/k529.json) | 711 |
| 530 | 9,587 | [8,885](witnesses/k530.json) | 702 |
| 531 | 9,601 | [9,118](witnesses/k531.json) | 483 |
| 532 | 9,669 | [9,351](witnesses/k532.json) | 318 |
| 533 | 9,673 | [9,435](witnesses/k533.json) | 238 |
| 534 | 9,678 | [9,585](witnesses/k534.json) | 93 |
| 535 | 9,679 | [9,599](witnesses/k535.json) | 80 |
| 536 | 9,686 | [9,604](witnesses/k536.json) | 82 |
| 537 | 9,703 | [9,678](witnesses/k537.json) | 25 |
| 538 | 9,708 | [9,679](witnesses/k538.json) | 29 |
| 539 | 9,711 | [9,686](witnesses/k539.json) | 25 |
| 540 | 9,716 | [9,705](witnesses/k540.json) | 11 |
| 541 | 9,723 | [9,709](witnesses/k541.json) | 14 |
| 542 | 9,724 | [9,711](witnesses/k542.json) | 13 |
| 543 | 9,726 | [9,716](witnesses/k543.json) | 10 |
| 544 | 9,733 | [9,723](witnesses/k544.json) | 10 |
| 545 | 9,743 | [9,724](witnesses/k545.json) | 19 |
| 546 | 9,744 | [9,726](witnesses/k546.json) | 18 |
| 547 | 9,749 | [9,733](witnesses/k547.json) | 16 |
| 548 | 9,756 | [9,743](witnesses/k548.json) | 13 |
| 549 | 9,758 | [9,744](witnesses/k549.json) | 14 |
| 550 | 9,759 | [9,749](witnesses/k550.json) | 10 |
| 551 | 9,766 | [9,756](witnesses/k551.json) | 10 |
| 552 | 9,773 | [9,758](witnesses/k552.json) | 15 |
| 553 | 9,790 | [9,759](witnesses/k553.json) | 31 |
| 554 | 9,794 | [9,766](witnesses/k554.json) | 28 |
| 555 | 9,804 | [9,773](witnesses/k555.json) | 31 |
| 556 | 9,807 | [9,802](witnesses/k556.json) | 5 |
| 557 | 9,812 | [9,807](witnesses/k557.json) | 5 |
| 558 | 9,820 | [9,812](witnesses/k558.json) | 8 |
| 559 | 9,825 | [9,820](witnesses/k559.json) | 5 |
| 560 | 9,830 | [9,825](witnesses/k560.json) | 5 |
| 561 | 10,181 | [9,830](witnesses/k561.json) | 351 |
| 562 | 10,190 | [9,873](witnesses/k562.json) | 317 |
| 563 | 10,203 | [9,877](witnesses/k563.json) | 326 |
| 564 | 10,228 | [9,893](witnesses/k564.json) | 335 |
| 565 | 10,245 | [9,901](witnesses/k565.json) | 344 |
| 566 | 10,254 | [10,176](witnesses/k566.json) | 78 |
| 567 | 10,266 | [10,185](witnesses/k567.json) | 81 |
| 568 | 10,280 | [10,182](witnesses/k568.json) | 98 |
| 569 | 10,293 | [10,199](witnesses/k569.json) | 94 |
| 570 | 10,307 | [10,263](witnesses/k570.json) | 44 |
| 571 | 10,319 | [10,309](witnesses/k571.json) | 10 |
| 572 | 10,361 | [10,340](witnesses/k572.json) | 21 |
| 573 | 10,521 | [10,421](witnesses/k573.json) | 100 |
| 574 | 10,664 | [10,477](witnesses/k574.json) | 187 |
| 575 | 10,671 | [10,484](witnesses/k575.json) | 187 |
| 576 | 10,685 | [10,491](witnesses/k576.json) | 194 |
| 577 | 10,719 | [10,555](witnesses/k577.json) | 164 |
| 578 | 10,727 | [10,564](witnesses/k578.json) | 163 |
| 579 | 10,729 | [10,590](witnesses/k579.json) | 139 |
| 580 | 10,733 | [10,597](witnesses/k580.json) | 136 |
| 581 | 10,742 | [10,607](witnesses/k581.json) | 135 |
| 582 | 10,749 | [10,613](witnesses/k582.json) | 136 |
| 583 | 10,752 | [10,620](witnesses/k583.json) | 132 |
| 584 | 10,756 | [10,630](witnesses/k584.json) | 126 |
| 585 | 10,760 | [10,630](witnesses/k585.json) | 130 |
| 586 | 10,764 | [10,694](witnesses/k586.json) | 70 |
| 587 | 10,773 | [10,734](witnesses/k587.json) | 39 |
| 588 | 10,782 | [10,741](witnesses/k588.json) | 41 |
| 589 | 10,800 | [10,749](witnesses/k589.json) | 51 |
| 590 | 10,809 | [10,753](witnesses/k590.json) | 56 |
| 591 | 10,845 | [10,759](witnesses/k591.json) | 86 |
| 592 | 10,859 | [10,766](witnesses/k592.json) | 93 |
| 593 | 10,878 | [10,769](witnesses/k593.json) | 109 |
| 594 | 10,894 | [10,776](witnesses/k594.json) | 118 |
| 595 | 10,900 | [10,783](witnesses/k595.json) | 117 |
| 596 | 10,907 | [10,806](witnesses/k596.json) | 101 |
| 597 | 10,912 | [10,807](witnesses/k597.json) | 105 |
| 598 | 10,920 | [10,809](witnesses/k598.json) | 111 |
| 599 | 10,925 | [10,816](witnesses/k599.json) | 109 |

### Sizes 600-699

| Set size | Earlier width | This work and witness | Positions saved |
| ---: | ---: | ---: | ---: |
| 600 | 10,930 | [10,827](witnesses/k600.json) | 103 |
| 601 | 10,945 | [10,832](witnesses/k601.json) | 113 |
| 602 | 10,950 | [10,839](witnesses/k602.json) | 111 |
| 603 | 10,959 | [10,840](witnesses/k603.json) | 119 |
| 604 | 10,963 | [10,842](witnesses/k604.json) | 121 |
| 605 | 10,968 | [10,849](witnesses/k605.json) | 119 |
| 606 | 10,977 | [10,856](witnesses/k606.json) | 121 |
| 607 | 11,019 | [10,920](witnesses/k607.json) | 99 |
| 608 | 11,021 | [10,985](witnesses/k608.json) | 36 |
| 609 | 11,031 | [10,988](witnesses/k609.json) | 43 |
| 610 | 11,037 | [10,995](witnesses/k610.json) | 42 |
| 611 | 11,039 | [11,025](witnesses/k611.json) | 14 |
| 612 | 11,044 | [11,026](witnesses/k612.json) | 18 |
| 613 | 11,048 | [11,028](witnesses/k613.json) | 20 |
| 614 | 11,053 | [11,035](witnesses/k614.json) | 18 |
| 615 | 11,054 | [11,051](witnesses/k615.json) | 3 |
| 616 | 11,061 | [11,058](witnesses/k616.json) | 3 |
| 617 | 11,078 | [11,061](witnesses/k617.json) | 17 |
| 618 | 11,083 | [11,068](witnesses/k618.json) | 15 |
| 619 | 11,086 | [11,075](witnesses/k619.json) | 11 |
| 641 | 11,549 | [11,268](witnesses/k641.json) | 281 |
| 642 | 11,654 | [11,276](witnesses/k642.json) | 378 |
| 643 | 11,922 | [11,448](witnesses/k643.json) | 474 |
| 644 | 12,084 | [11,450](witnesses/k644.json) | 634 |
| 645 | 12,964 | [11,706](witnesses/k645.json) | 1,258 |
| 646 | 13,031 | [11,688](witnesses/k646.json) | 1,343 |
| 647 | 13,038 | [11,857](witnesses/k647.json) | 1,181 |
| 648 | 13,204 | [11,864](witnesses/k648.json) | 1,340 |
| 649 | 13,240 | [11,894](witnesses/k649.json) | 1,346 |
| 650 | 13,300 | [12,067](witnesses/k650.json) | 1,233 |
| 651 | 13,389 | [12,187](witnesses/k651.json) | 1,202 |
| 652 | 13,398 | [12,251](witnesses/k652.json) | 1,147 |
| 653 | 13,525 | [12,318](witnesses/k653.json) | 1,207 |
| 654 | 13,545 | [12,431](witnesses/k654.json) | 1,114 |
| 655 | 13,573 | [13,296](witnesses/k655.json) | 277 |
| 656 | 13,627 | [13,468](witnesses/k656.json) | 159 |
| 657 | 13,657 | [13,516](witnesses/k657.json) | 141 |
| 658 | 13,676 | [13,602](witnesses/k658.json) | 74 |
| 659 | 13,707 | [13,610](witnesses/k659.json) | 97 |
| 660 | 13,715 | [13,635](witnesses/k660.json) | 80 |
| 661 | 13,776 | [13,692](witnesses/k661.json) | 84 |
| 662 | 13,781 | [13,745](witnesses/k662.json) | 36 |
| 663 | 13,825 | [13,786](witnesses/k663.json) | 39 |
| 664 | 13,832 | [13,792](witnesses/k664.json) | 40 |
| 665 | 13,866 | [13,836](witnesses/k665.json) | 30 |
| 666 | 13,869 | [13,841](witnesses/k666.json) | 28 |
| 667 | 13,874 | [13,848](witnesses/k667.json) | 26 |
| 668 | 13,881 | [13,849](witnesses/k668.json) | 32 |
| 669 | 13,883 | [13,851](witnesses/k669.json) | 32 |
| 670 | 13,884 | [13,858](witnesses/k670.json) | 26 |
| 671 | 13,891 | [13,868](witnesses/k671.json) | 23 |
| 672 | 13,898 | [13,869](witnesses/k672.json) | 29 |
| 673 | 13,915 | [13,874](witnesses/k673.json) | 41 |
| 674 | 13,919 | [13,881](witnesses/k674.json) | 38 |
| 675 | 13,929 | [13,883](witnesses/k675.json) | 46 |
| 676 | 13,932 | [13,884](witnesses/k676.json) | 48 |
| 677 | 13,937 | [13,891](witnesses/k677.json) | 46 |
| 678 | 13,945 | [13,898](witnesses/k678.json) | 47 |
| 679 | 13,950 | [13,927](witnesses/k679.json) | 23 |
| 680 | 13,955 | [13,934](witnesses/k680.json) | 21 |
| 681 | 14,576 | [13,950](witnesses/k681.json) | 626 |
| 682 | 14,577 | [13,955](witnesses/k682.json) | 622 |
| 683 | 14,579 | [13,975](witnesses/k683.json) | 604 |
| 684 | 14,581 | [13,978](witnesses/k684.json) | 603 |
| 685 | 14,587 | [13,998](witnesses/k685.json) | 589 |
| 686 | 14,588 | [14,010](witnesses/k686.json) | 578 |
| 687 | 14,594 | [14,277](witnesses/k687.json) | 317 |
| 688 | 14,596 | [14,293](witnesses/k688.json) | 303 |
| 689 | 14,606 | [14,568](witnesses/k689.json) | 38 |
| 690 | 14,612 | [14,581](witnesses/k690.json) | 31 |
| 691 | 14,614 | [14,587](witnesses/k691.json) | 27 |
| 692 | 14,619 | [14,588](witnesses/k692.json) | 31 |
| 693 | 14,623 | [14,594](witnesses/k693.json) | 29 |
| 694 | 14,628 | [14,596](witnesses/k694.json) | 32 |
| 695 | 14,629 | [14,606](witnesses/k695.json) | 23 |
| 696 | 14,636 | [14,612](witnesses/k696.json) | 24 |
| 697 | 14,653 | [14,614](witnesses/k697.json) | 39 |
| 698 | 14,658 | [14,619](witnesses/k698.json) | 39 |
| 699 | 14,661 | [14,623](witnesses/k699.json) | 38 |

### Sizes 700-799

| Set size | Earlier width | This work and witness | Positions saved |
| ---: | ---: | ---: | ---: |
| 700 | 14,666 | [14,628](witnesses/k700.json) | 38 |
| 701 | 14,673 | [14,629](witnesses/k701.json) | 44 |
| 702 | 14,674 | [14,636](witnesses/k702.json) | 38 |
| 703 | 14,676 | [14,655](witnesses/k703.json) | 21 |
| 704 | 14,683 | [14,659](witnesses/k704.json) | 24 |
| 705 | 14,693 | [14,661](witnesses/k705.json) | 32 |
| 706 | 14,694 | [14,666](witnesses/k706.json) | 28 |
| 707 | 14,699 | [14,673](witnesses/k707.json) | 26 |
| 708 | 14,706 | [14,674](witnesses/k708.json) | 32 |
| 709 | 14,708 | [14,676](witnesses/k709.json) | 32 |
| 710 | 14,709 | [14,683](witnesses/k710.json) | 26 |
| 711 | 14,716 | [14,693](witnesses/k711.json) | 23 |
| 712 | 14,723 | [14,694](witnesses/k712.json) | 29 |
| 713 | 14,740 | [14,699](witnesses/k713.json) | 41 |
| 714 | 14,744 | [14,706](witnesses/k714.json) | 38 |
| 715 | 14,754 | [14,708](witnesses/k715.json) | 46 |
| 716 | 14,757 | [14,709](witnesses/k716.json) | 48 |
| 717 | 14,762 | [14,716](witnesses/k717.json) | 46 |
| 718 | 14,770 | [14,723](witnesses/k718.json) | 47 |
| 719 | 14,775 | [14,752](witnesses/k719.json) | 23 |
| 720 | 14,780 | [14,759](witnesses/k720.json) | 21 |
| 721 | 15,676 | [14,775](witnesses/k721.json) | 901 |
| 722 | 15,677 | [14,780](witnesses/k722.json) | 897 |
| 723 | 15,679 | [14,787](witnesses/k723.json) | 892 |
| 724 | 15,681 | [14,803](witnesses/k724.json) | 878 |
| 725 | 15,687 | [14,823](witnesses/k725.json) | 864 |
| 726 | 15,688 | [14,827](witnesses/k726.json) | 861 |
| 727 | 15,694 | [14,843](witnesses/k727.json) | 851 |
| 728 | 15,696 | [15,126](witnesses/k728.json) | 570 |
| 729 | 15,706 | [15,401](witnesses/k729.json) | 305 |
| 730 | 15,712 | [15,676](witnesses/k730.json) | 36 |
| 731 | 15,714 | [15,683](witnesses/k731.json) | 31 |
| 732 | 15,719 | [15,687](witnesses/k732.json) | 32 |
| 733 | 15,723 | [15,688](witnesses/k733.json) | 35 |
| 734 | 15,728 | [15,694](witnesses/k734.json) | 34 |
| 735 | 15,729 | [15,705](witnesses/k735.json) | 24 |
| 736 | 15,736 | [15,711](witnesses/k736.json) | 25 |
| 737 | 15,753 | [15,714](witnesses/k737.json) | 39 |
| 738 | 15,758 | [15,719](witnesses/k738.json) | 39 |
| 739 | 15,761 | [15,723](witnesses/k739.json) | 38 |
| 740 | 15,766 | [15,728](witnesses/k740.json) | 38 |
| 741 | 15,773 | [15,729](witnesses/k741.json) | 44 |
| 742 | 15,774 | [15,736](witnesses/k742.json) | 38 |
| 743 | 15,776 | [15,755](witnesses/k743.json) | 21 |
| 744 | 15,783 | [15,759](witnesses/k744.json) | 24 |
| 745 | 15,793 | [15,761](witnesses/k745.json) | 32 |
| 746 | 15,794 | [15,766](witnesses/k746.json) | 28 |
| 747 | 15,799 | [15,773](witnesses/k747.json) | 26 |
| 748 | 15,806 | [15,774](witnesses/k748.json) | 32 |
| 749 | 15,808 | [15,776](witnesses/k749.json) | 32 |
| 750 | 15,809 | [15,783](witnesses/k750.json) | 26 |
| 751 | 15,816 | [15,793](witnesses/k751.json) | 23 |
| 752 | 15,823 | [15,794](witnesses/k752.json) | 29 |
| 753 | 15,840 | [15,799](witnesses/k753.json) | 41 |
| 754 | 15,844 | [15,806](witnesses/k754.json) | 38 |
| 755 | 15,854 | [15,808](witnesses/k755.json) | 46 |
| 756 | 15,857 | [15,809](witnesses/k756.json) | 48 |
| 757 | 15,862 | [15,816](witnesses/k757.json) | 46 |
| 758 | 15,870 | [15,823](witnesses/k758.json) | 47 |
| 759 | 15,875 | [15,852](witnesses/k759.json) | 23 |
| 760 | 15,880 | [15,859](witnesses/k760.json) | 21 |
| 761 | 17,051 | [15,875](witnesses/k761.json) | 1,176 |
| 762 | 17,052 | [15,880](witnesses/k762.json) | 1,172 |
| 763 | 17,054 | [15,887](witnesses/k763.json) | 1,167 |
| 764 | 17,056 | [15,903](witnesses/k764.json) | 1,153 |
| 765 | 17,062 | [15,923](witnesses/k765.json) | 1,139 |
| 766 | 17,063 | [15,927](witnesses/k766.json) | 1,136 |
| 767 | 17,069 | [15,943](witnesses/k767.json) | 1,126 |
| 768 | 17,071 | [16,218](witnesses/k768.json) | 853 |
| 769 | 17,078 | [16,501](witnesses/k769.json) | 577 |
| 770 | 17,083 | [16,776](witnesses/k770.json) | 307 |
| 771 | 17,089 | [17,056](witnesses/k771.json) | 33 |
| 772 | 17,094 | [17,062](witnesses/k772.json) | 32 |
| 773 | 17,098 | [17,063](witnesses/k773.json) | 35 |
| 774 | 17,103 | [17,069](witnesses/k774.json) | 34 |
| 775 | 17,104 | [17,071](witnesses/k775.json) | 33 |
| 776 | 17,111 | [17,081](witnesses/k776.json) | 30 |
| 777 | 17,128 | [17,087](witnesses/k777.json) | 41 |
| 778 | 17,133 | [17,089](witnesses/k778.json) | 44 |
| 779 | 17,136 | [17,094](witnesses/k779.json) | 42 |
| 780 | 17,141 | [17,098](witnesses/k780.json) | 43 |
| 781 | 17,148 | [17,103](witnesses/k781.json) | 45 |
| 782 | 17,149 | [17,104](witnesses/k782.json) | 45 |
| 783 | 17,151 | [17,111](witnesses/k783.json) | 40 |
| 784 | 17,158 | [17,130](witnesses/k784.json) | 28 |
| 785 | 17,168 | [17,134](witnesses/k785.json) | 34 |
| 786 | 17,169 | [17,136](witnesses/k786.json) | 33 |
| 787 | 17,174 | [17,141](witnesses/k787.json) | 33 |
| 788 | 17,181 | [17,148](witnesses/k788.json) | 33 |
| 789 | 17,183 | [17,149](witnesses/k789.json) | 34 |
| 790 | 17,184 | [17,151](witnesses/k790.json) | 33 |
| 791 | 17,191 | [17,158](witnesses/k791.json) | 33 |
| 792 | 17,198 | [17,168](witnesses/k792.json) | 30 |
| 793 | 17,215 | [17,169](witnesses/k793.json) | 46 |
| 794 | 17,219 | [17,174](witnesses/k794.json) | 45 |
| 795 | 17,229 | [17,181](witnesses/k795.json) | 48 |
| 796 | 17,232 | [17,183](witnesses/k796.json) | 49 |
| 797 | 17,237 | [17,184](witnesses/k797.json) | 53 |
| 798 | 17,245 | [17,191](witnesses/k798.json) | 54 |
| 799 | 17,250 | [17,198](witnesses/k799.json) | 52 |

### Sizes 800-899

| Set size | Earlier width | This work and witness | Positions saved |
| ---: | ---: | ---: | ---: |
| 800 | 17,255 | [17,227](witnesses/k800.json) | 28 |
| 801 | 17,690 | [17,234](witnesses/k801.json) | 456 |
| 802 | 17,707 | [17,250](witnesses/k802.json) | 457 |
| 803 | 17,711 | [17,255](witnesses/k803.json) | 456 |
| 865 | 20,193 | [19,316](witnesses/k865.json) | 877 |
| 866 | 20,194 | [19,446](witnesses/k866.json) | 748 |
| 867 | 20,199 | [20,161](witnesses/k867.json) | 38 |
| 868 | 20,206 | [20,166](witnesses/k868.json) | 40 |
| 869 | 20,208 | [20,173](witnesses/k869.json) | 35 |
| 870 | 20,209 | [20,174](witnesses/k870.json) | 35 |
| 871 | 20,216 | [20,176](witnesses/k871.json) | 40 |
| 872 | 20,223 | [20,183](witnesses/k872.json) | 40 |
| 873 | 20,240 | [20,193](witnesses/k873.json) | 47 |
| 874 | 20,244 | [20,194](witnesses/k874.json) | 50 |
| 875 | 20,254 | [20,199](witnesses/k875.json) | 55 |
| 876 | 20,257 | [20,206](witnesses/k876.json) | 51 |
| 877 | 20,262 | [20,208](witnesses/k877.json) | 54 |
| 878 | 20,270 | [20,209](witnesses/k878.json) | 61 |
| 879 | 20,275 | [20,216](witnesses/k879.json) | 59 |
| 880 | 20,280 | [20,223](witnesses/k880.json) | 57 |
| 881 | 20,945 | [20,252](witnesses/k881.json) | 693 |
| 882 | 20,954 | [20,259](witnesses/k882.json) | 695 |
| 883 | 21,009 | [20,275](witnesses/k883.json) | 734 |
| 884 | 21,615 | [20,285](witnesses/k884.json) | 1,330 |
| 885 | 21,782 | [20,300](witnesses/k885.json) | 1,482 |
| 886 | 21,788 | [20,303](witnesses/k886.json) | 1,485 |
| 887 | 21,795 | [20,323](witnesses/k887.json) | 1,472 |
| 888 | 21,800 | [20,335](witnesses/k888.json) | 1,465 |
| 889 | 21,813 | [20,618](witnesses/k889.json) | 1,195 |
| 890 | 21,816 | [20,901](witnesses/k890.json) | 915 |
| 891 | 21,821 | [21,112](witnesses/k891.json) | 709 |
| 892 | 21,842 | [21,128](witnesses/k892.json) | 714 |
| 893 | 21,862 | [21,148](witnesses/k893.json) | 714 |
| 894 | 21,870 | [21,152](witnesses/k894.json) | 718 |
| 895 | 21,875 | [21,163](witnesses/k895.json) | 712 |
| 896 | 21,903 | [21,172](witnesses/k896.json) | 731 |
| 897 | 21,995 | [21,179](witnesses/k897.json) | 816 |
| 898 | 22,079 | [21,182](witnesses/k898.json) | 897 |
| 899 | 22,084 | [21,202](witnesses/k899.json) | 882 |

### Sizes 900-984

| Set size | Earlier width | This work and witness | Positions saved |
| ---: | ---: | ---: | ---: |
| 900 | 22,096 | [21,221](witnesses/k900.json) | 875 |
| 901 | 22,098 | [21,241](witnesses/k901.json) | 857 |
| 902 | 22,100 | [21,260](witnesses/k902.json) | 840 |
| 903 | 22,106 | [21,909](witnesses/k903.json) | 197 |
| 904 | 22,112 | [21,920](witnesses/k904.json) | 192 |
| 905 | 22,122 | [22,069](witnesses/k905.json) | 53 |
| 906 | 22,124 | [22,074](witnesses/k906.json) | 50 |
| 907 | 22,129 | [22,083](witnesses/k907.json) | 46 |
| 908 | 22,135 | [22,096](witnesses/k908.json) | 39 |
| 909 | 22,147 | [22,098](witnesses/k909.json) | 49 |
| 910 | 22,148 | [22,100](witnesses/k910.json) | 48 |
| 911 | 22,153 | [22,106](witnesses/k911.json) | 47 |
| 912 | 22,158 | [22,112](witnesses/k912.json) | 46 |
| 913 | 22,359 | [22,122](witnesses/k913.json) | 237 |
| 914 | 22,368 | [22,124](witnesses/k914.json) | 244 |
| 915 | 22,454 | [22,129](witnesses/k915.json) | 325 |
| 916 | 22,457 | [22,135](witnesses/k916.json) | 322 |
| 917 | 22,462 | [22,147](witnesses/k917.json) | 315 |
| 918 | 22,470 | [22,148](witnesses/k918.json) | 322 |
| 919 | 22,475 | [22,153](witnesses/k919.json) | 322 |
| 920 | 22,480 | [22,158](witnesses/k920.json) | 322 |
| 921 | 22,826 | [22,423](witnesses/k921.json) | 403 |
| 922 | 22,827 | [22,416](witnesses/k922.json) | 411 |
| 923 | 22,829 | [22,423](witnesses/k923.json) | 406 |
| 924 | 22,831 | [22,440](witnesses/k924.json) | 391 |
| 925 | 22,837 | [22,444](witnesses/k925.json) | 393 |
| 926 | 22,838 | [22,454](witnesses/k926.json) | 384 |
| 927 | 22,844 | [22,457](witnesses/k927.json) | 387 |
| 928 | 22,846 | [22,462](witnesses/k928.json) | 384 |
| 929 | 22,856 | [22,470](witnesses/k929.json) | 386 |
| 930 | 22,862 | [22,475](witnesses/k930.json) | 387 |
| 931 | 22,864 | [22,551](witnesses/k931.json) | 313 |
| 932 | 22,869 | [22,820](witnesses/k932.json) | 49 |
| 933 | 22,873 | [22,838](witnesses/k933.json) | 35 |
| 934 | 22,878 | [22,840](witnesses/k934.json) | 38 |
| 935 | 22,879 | [22,844](witnesses/k935.json) | 35 |
| 936 | 22,886 | [22,846](witnesses/k936.json) | 40 |
| 937 | 22,903 | [22,858](witnesses/k937.json) | 45 |
| 938 | 22,908 | [22,862](witnesses/k938.json) | 46 |
| 939 | 22,911 | [22,864](witnesses/k939.json) | 47 |
| 940 | 22,916 | [22,869](witnesses/k940.json) | 47 |
| 941 | 22,923 | [22,873](witnesses/k941.json) | 50 |
| 942 | 22,924 | [22,878](witnesses/k942.json) | 46 |
| 943 | 22,926 | [22,879](witnesses/k943.json) | 47 |
| 944 | 22,933 | [22,893](witnesses/k944.json) | 40 |
| 945 | 22,943 | [22,905](witnesses/k945.json) | 38 |
| 946 | 22,944 | [22,909](witnesses/k946.json) | 35 |
| 947 | 22,949 | [22,911](witnesses/k947.json) | 38 |
| 948 | 22,956 | [22,916](witnesses/k948.json) | 40 |
| 949 | 22,958 | [22,923](witnesses/k949.json) | 35 |
| 950 | 22,959 | [22,924](witnesses/k950.json) | 35 |
| 951 | 22,966 | [22,926](witnesses/k951.json) | 40 |
| 952 | 22,973 | [22,938](witnesses/k952.json) | 35 |
| 953 | 22,990 | [22,943](witnesses/k953.json) | 47 |
| 954 | 22,994 | [22,944](witnesses/k954.json) | 50 |
| 955 | 23,004 | [22,949](witnesses/k955.json) | 55 |
| 956 | 23,007 | [22,956](witnesses/k956.json) | 51 |
| 957 | 23,012 | [22,958](witnesses/k957.json) | 54 |
| 958 | 23,020 | [22,959](witnesses/k958.json) | 61 |
| 959 | 23,025 | [23,002](witnesses/k959.json) | 23 |
| 960 | 23,030 | [23,007](witnesses/k960.json) | 23 |
| 961 | 24,190 | [23,012](witnesses/k961.json) | 1,178 |
| 962 | 24,199 | [23,020](witnesses/k962.json) | 1,179 |
| 963 | 24,208 | [23,025](witnesses/k963.json) | 1,183 |
| 964 | 24,213 | [23,030](witnesses/k964.json) | 1,183 |
| 965 | 24,219 | [23,073](witnesses/k965.json) | 1,146 |
| 966 | 24,236 | [23,077](witnesses/k966.json) | 1,159 |
| 967 | 24,241 | [23,093](witnesses/k967.json) | 1,148 |
| 968 | 24,246 | [23,101](witnesses/k968.json) | 1,145 |
| 969 | 24,251 | [23,651](witnesses/k969.json) | 600 |
| 970 | 24,268 | [24,201](witnesses/k970.json) | 67 |
| 971 | 24,289 | [24,244](witnesses/k971.json) | 45 |
| 972 | 24,322 | [24,249](witnesses/k972.json) | 73 |
| 973 | 24,324 | [24,264](witnesses/k973.json) | 60 |
| 974 | 24,326 | [24,269](witnesses/k974.json) | 57 |
| 975 | 24,331 | [24,286](witnesses/k975.json) | 45 |
| 976 | 24,347 | [24,295](witnesses/k976.json) | 52 |
| 977 | 24,356 | [24,309](witnesses/k977.json) | 47 |
| 978 | 24,362 | [24,321](witnesses/k978.json) | 41 |
| 979 | 24,369 | [24,326](witnesses/k979.json) | 43 |
| 980 | 24,430 | [24,326](witnesses/k980.json) | 104 |
| 981 | 24,448 | [24,341](witnesses/k981.json) | 107 |
| 982 | 24,454 | [24,355](witnesses/k982.json) | 99 |
| 983 | 24,455 | [24,380](witnesses/k983.json) | 75 |
| 984 | 24,461 | [24,389](witnesses/k984.json) | 72 |

### Sizes 1009-1024

| Set size | Earlier width | This work and witness | Positions saved |
| ---: | ---: | ---: | ---: |
| 1009 | 25,429 | [25,253](witnesses/k1009.json) | 176 |
| 1010 | 25,501 | [25,273](witnesses/k1010.json) | 228 |
| 1011 | 25,510 | [25,277](witnesses/k1011.json) | 233 |
| 1012 | 25,527 | [25,297](witnesses/k1012.json) | 230 |
| 1013 | 25,535 | [25,471](witnesses/k1013.json) | 64 |
| 1014 | 25,544 | [25,493](witnesses/k1014.json) | 51 |
| 1015 | 25,557 | [25,500](witnesses/k1015.json) | 57 |
| 1016 | 25,580 | [25,520](witnesses/k1016.json) | 60 |
| 1017 | 25,599 | [25,521](witnesses/k1017.json) | 78 |
| 1018 | 25,608 | [25,535](witnesses/k1018.json) | 73 |
| 1019 | 25,620 | [25,557](witnesses/k1019.json) | 63 |
| 1020 | 25,637 | [25,574](witnesses/k1020.json) | 63 |
| 1021 | 25,649 | [25,610](witnesses/k1021.json) | 39 |
| 1022 | 25,661 | [25,619](witnesses/k1022.json) | 42 |
| 1023 | 25,673 | [25,654](witnesses/k1023.json) | 19 |
| 1024 | 25,715 | [25,664](witnesses/k1024.json) | 51 |

## Gemma 4 example

The `budget-best-v1` experiment uses rule SFT, online tree-search RL and a
separate expert imitation update. See [the protocol](../../docs/ssset.md) and
[dataset schemas and regeneration](DATASETS.md).

For single-GPU inference, see the [menu example](../../docs/inference.md#salem-spencer-sets). For the older eight-shard evaluation, obtain a merged SFT model, an RL adapter, and a seed JSON object with a `sets` list of valid predecessor sets. Read [the protocol](../../docs/ssset.md) before comparing runs.

## Setup

With sibling `extremal` and `llmcosolver` checkouts, from this directory:

```sh
python -m pip install -e '../../../extremal[data]' -e ../.. -e .
python -m gemma4_ssset --help
```

For GPU runs use Python 3.12, a CUDA 13-compatible host and
`python -m pip install -r requirements-gpu.txt`. The Torch/vLLM versions are a
matched pair. The historical CUDA 12.9 runs used a different backend; recheck
model logprobs and adapter compatibility before continuing an experiment.
Load trusted local models and checkpoints only: the Accelerate sharded-index
[advisory](https://github.com/advisories/GHSA-4j2p-28q2-5m79) has no confirmed patched release.

## Training

Follow [the download instructions](DATASETS.md) and set `EXTREMAL_DATA_DIR` to
`$DATA`. Set `BASE_MODEL` to a trusted local base model. Run the following
commands inside a GPU allocation.

```sh
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset sft \
  --model "$BASE_MODEL" --data "$EXTREMAL_DATA_DIR/gemma4_ssset/rules" --max_steps 32 --out outputs/sft
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset rl \
  --model outputs/sft/merged --fresh \
  --roots "$EXTREMAL_DATA_DIR/gemma4_ssset/roots/train.parquet" \
  --repair "$EXTREMAL_DATA_DIR/gemma4_ssset/repairs/train.parquet" --output outputs/rl --steps 1060
```

Use `gemma4-ssset eval --help` for evaluation options. Checkpoint, output and
seed paths must point to your own files. The published
[adapters](https://huggingface.co/rl-bandit-lab/gemma4_ssset/tree/publication-review-20261213) are separate from
the dataset. Merge the SFT adapter into the pinned raw base before using RL adapters.

## Resume a published checkpoint

Run from this directory with the [base model and data](../../docs/inference.md) staged in absolute paths. Set `BASE_MODEL` to the pinned raw base. The Hub contains steps 200, 449, 910 and 1060. The recorded SSSet SFT adapter is BF16. Use the archived SFT weights to recover the historical reference. A fresh training run with the current FP32 training code can differ.

```bash
export M="$PWD/../../../assets/ssset"
export STEP=1060
hf download rl-bandit-lab/gemma4_ssset --revision fbac53d0ec82b09fb9c4c120ac360983d41bd7d5 --local-dir "$M"
(cd "$M" && sha256sum -c SHA256SUMS)
REF=$(mktemp -d /tmp/ssset.XXXXXXXX)
python infer.py --base "$BASE_MODEL" --adapters "$M" --merge-out "$REF/merged"
mkdir "$REF/state"
cp "$M/training_state/checkpoint-$STEP/"{train_step.json,optimizer.pt} "$REF/state/"
ln -s "$M/rl/checkpoint-$STEP" "$REF/state/lora_adapter"
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset rl \
  --model "$REF/merged" --resume-from "$REF/state" --steps "$((STEP+1))" \
  --roots "$EXTREMAL_DATA_DIR/gemma4_ssset/roots/train.parquet" \
  --repair "$EXTREMAL_DATA_DIR/gemma4_ssset/repairs/train.parquet" --output outputs/continued
```

Use a trusted snapshot and a GPU host with enough local storage for the merged base. The command requests one additional training step. Inspect `outputs/continued/metrics.jsonl` and `outputs/continued/resume_state/train_step.json`. The difficulty moving average restarts. For timed evaluation use `gemma4_ssset/evaluation/910-n145/seed.json`, its `settings.json` target list and `gemma4_ssset/evaluation/bridges/` as the predecessor inputs. The `original/` directory preserves the earlier rule tables, ungrouped source sets, frontier roots and the expert bank before and after retiming. Use the released `repairs/train.parquet` for the 192-turn run.
