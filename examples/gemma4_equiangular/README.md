# Equiangular lines

[All three problems](../../README.md#construction-results) · [Read and verify a witness](witnesses/README.md) · [Checksums](witnesses/SHA256SUMS) · [Sign construction and repair](#sign-construction-and-repair)

## Construction results

The table covers **293 dimensions**. Select a count in **This work** to open its exact witness. A set of lines in real dimension $d$ has common absolute cosine $\alpha$ when the absolute inner product between distinct unit representatives is $\alpha$. Larger sets give stronger lower bounds.

**Dimensions 67 and 68.** The historical comparison embeds the rank-43 [Taylor construction](https://arxiv.org/html/1801.04502v2#S3.SS1) at absolute cosine 1/7. The [364-line](witnesses/d67.npz) and [378-line](witnesses/d68.npz) witnesses use a [finite-plane construction](https://github.com/seanmamasde/extremal/blob/publication-review-20261213/extremal/problems/equiangular_lines/README.md#plane-construction) at 1/9. The 364 lines form the last-coordinate-zero section of the 378. A separate [348-line example](witnesses/d68-extension.npz) adds four lines to a [rank-68, 344-line parent](witnesses/d68-parent.npz) at 1/9. The table counts dimension 68 once.

[Coordinate search and starting witnesses for every dimension from 55 to 68](COORDINATES.md) · [Export a witness from a coordinate or sign policy](../../docs/geometry.md#export-a-witness)

The other 291 rows preserve the project's recorded comparisons. They include direct deductions and embeddings as well as published constructions. See [Greaves, Koolen, Munemasa and Szollosi](https://arxiv.org/html/1403.2155v3#S2) for background on the large families. The gains below use the historical comparisons. They do not establish current worldwide priority.

[67-320](#dimensions-67-320) · [1056-1099](#dimensions-1056-1099) · [1100-1199](#dimensions-1100-1199) · [1200-1267](#dimensions-1200-1267) · [4360-4432](#dimensions-4360-4432) · [4689-4708](#dimensions-4689-4708)

### Dimensions 67-320

| Dimension | Earlier lines | This work and witness | Gain | Absolute cosine |
| ---: | ---: | ---: | ---: | ---: |
| 67 | 344 | [364](witnesses/d67.npz) | +20 | 1/9 |
| 68 | 344 | [378](witnesses/d68.npz) | +34 | 1/9 |
| 69 | 400 | [406](witnesses/d69.npz) | +6 | 1/9 |
| 70 | 455 | [460](witnesses/d70.npz) | +5 | 1/9 |
| 71 | 519 | [521](witnesses/d71.npz) | +2 | 1/9 |
| 72 | 591 | [592](witnesses/d72.npz) | +1 | 1/9 |
| 75 | 784 | [820](witnesses/d75.npz) | +36 | 1/9 |
| 232 | 2,304 | [2,320](witnesses/d232.npz) | +16 | 1/15 |
| 233 | 2,560 | [2,576](witnesses/d233.npz) | +16 | 1/15 |
| 234 | 3,072 | [3,088](witnesses/d234.npz) | +16 | 1/15 |
| 275 | 5,164 | [5,400](witnesses/d275.npz) | +236 | 1/17 |
| 276 | 5,393 | [5,428](witnesses/d276.npz) | +35 | 1/17 |
| 277 | 5,643 | [5,644](witnesses/d277.npz) | +1 | 1/17 |
| 278 | 5,899 | [5,900](witnesses/d278.npz) | +1 | 1/17 |
| 279 | 6,155 | [6,156](witnesses/d279.npz) | +1 | 1/17 |
| 280 | 6,411 | [6,412](witnesses/d280.npz) | +1 | 1/17 |
| 287 | 8,203 | [8,224](witnesses/d287.npz) | +21 | 1/17 |
| 293 | 9,735 | [9,739](witnesses/d293.npz) | +4 | 1/17 |
| 294 | 9,991 | [9,995](witnesses/d294.npz) | +4 | 1/17 |
| 295 | 10,247 | [10,251](witnesses/d295.npz) | +4 | 1/17 |
| 296 | 10,503 | [10,507](witnesses/d296.npz) | +4 | 1/17 |
| 297 | 10,759 | [10,763](witnesses/d297.npz) | +4 | 1/17 |
| 298 | 11,015 | [11,019](witnesses/d298.npz) | +4 | 1/17 |
| 299 | 11,271 | [11,275](witnesses/d299.npz) | +4 | 1/17 |
| 300 | 11,527 | [11,531](witnesses/d300.npz) | +4 | 1/17 |
| 301 | 11,783 | [11,787](witnesses/d301.npz) | +4 | 1/17 |
| 302 | 12,039 | [12,043](witnesses/d302.npz) | +4 | 1/17 |
| 303 | 12,295 | [12,299](witnesses/d303.npz) | +4 | 1/17 |
| 304 | 12,551 | [12,555](witnesses/d304.npz) | +4 | 1/17 |
| 305 | 12,802 | [12,807](witnesses/d305.npz) | +5 | 1/17 |
| 306 | 13,058 | [13,063](witnesses/d306.npz) | +5 | 1/17 |
| 307 | 13,314 | [13,319](witnesses/d307.npz) | +5 | 1/17 |
| 308 | 13,570 | [13,575](witnesses/d308.npz) | +5 | 1/17 |
| 309 | 13,826 | [13,831](witnesses/d309.npz) | +5 | 1/17 |
| 310 | 14,082 | [14,087](witnesses/d310.npz) | +5 | 1/17 |
| 311 | 14,338 | [14,343](witnesses/d311.npz) | +5 | 1/17 |
| 312 | 14,594 | [14,599](witnesses/d312.npz) | +5 | 1/17 |
| 313 | 14,850 | [14,855](witnesses/d313.npz) | +5 | 1/17 |
| 314 | 15,106 | [15,111](witnesses/d314.npz) | +5 | 1/17 |
| 315 | 15,362 | [15,367](witnesses/d315.npz) | +5 | 1/17 |
| 316 | 15,618 | [15,623](witnesses/d316.npz) | +5 | 1/17 |
| 317 | 15,874 | [15,879](witnesses/d317.npz) | +5 | 1/17 |
| 318 | 16,130 | [16,135](witnesses/d318.npz) | +5 | 1/17 |
| 319 | 16,386 | [16,391](witnesses/d319.npz) | +5 | 1/17 |
| 320 | 16,642 | [16,647](witnesses/d320.npz) | +5 | 1/17 |

### Dimensions 1056-1099

| Dimension | Earlier lines | This work and witness | Gain | Absolute cosine |
| ---: | ---: | ---: | ---: | ---: |
| 1056 | 33,830 | [33,838](witnesses/d1056.npz) | +8 | 1/33 |
| 1057 | 34,823 | [34,831](witnesses/d1057.npz) | +8 | 1/33 |
| 1058 | 35,847 | [35,855](witnesses/d1058.npz) | +8 | 1/33 |
| 1059 | 36,896 | [37,044](witnesses/d1059.npz) | +148 | 1/33 |
| 1060 | 37,895 | [37,903](witnesses/d1060.npz) | +8 | 1/33 |
| 1061 | 38,919 | [38,927](witnesses/d1061.npz) | +8 | 1/33 |
| 1062 | 39,943 | [39,951](witnesses/d1062.npz) | +8 | 1/33 |
| 1063 | 40,967 | [40,975](witnesses/d1063.npz) | +8 | 1/33 |
| 1064 | 41,996 | [42,007](witnesses/d1064.npz) | +11 | 1/33 |
| 1065 | 43,015 | [43,023](witnesses/d1065.npz) | +8 | 1/33 |
| 1066 | 44,039 | [44,047](witnesses/d1066.npz) | +8 | 1/33 |
| 1067 | 45,063 | [45,071](witnesses/d1067.npz) | +8 | 1/33 |
| 1068 | 46,087 | [46,095](witnesses/d1068.npz) | +8 | 1/33 |
| 1069 | 47,111 | [47,119](witnesses/d1069.npz) | +8 | 1/33 |
| 1070 | 48,135 | [48,143](witnesses/d1070.npz) | +8 | 1/33 |
| 1071 | 49,159 | [49,167](witnesses/d1071.npz) | +8 | 1/33 |
| 1072 | 50,183 | [50,191](witnesses/d1072.npz) | +8 | 1/33 |
| 1073 | 51,207 | [51,215](witnesses/d1073.npz) | +8 | 1/33 |
| 1074 | 52,231 | [52,238](witnesses/d1074.npz) | +7 | 1/33 |
| 1075 | 53,255 | [53,262](witnesses/d1075.npz) | +7 | 1/33 |
| 1076 | 54,279 | [54,286](witnesses/d1076.npz) | +7 | 1/33 |
| 1077 | 55,303 | [55,310](witnesses/d1077.npz) | +7 | 1/33 |
| 1078 | 56,327 | [56,334](witnesses/d1078.npz) | +7 | 1/33 |
| 1079 | 57,351 | [57,357](witnesses/d1079.npz) | +6 | 1/33 |
| 1080 | 58,375 | [58,381](witnesses/d1080.npz) | +6 | 1/33 |
| 1081 | 59,399 | [59,405](witnesses/d1081.npz) | +6 | 1/33 |
| 1082 | 60,423 | [60,429](witnesses/d1082.npz) | +6 | 1/33 |
| 1083 | 61,447 | [61,453](witnesses/d1083.npz) | +6 | 1/33 |
| 1084 | 62,471 | [62,477](witnesses/d1084.npz) | +6 | 1/33 |
| 1085 | 63,495 | [63,501](witnesses/d1085.npz) | +6 | 1/33 |
| 1086 | 64,519 | [64,525](witnesses/d1086.npz) | +6 | 1/33 |
| 1087 | 65,543 | [65,549](witnesses/d1087.npz) | +6 | 1/33 |
| 1088 | 66,567 | [66,573](witnesses/d1088.npz) | +6 | 1/33 |
| 1089 | 67,591 | [67,597](witnesses/d1089.npz) | +6 | 1/33 |
| 1090 | 68,615 | [68,621](witnesses/d1090.npz) | +6 | 1/33 |
| 1091 | 69,639 | [69,645](witnesses/d1091.npz) | +6 | 1/33 |
| 1092 | 70,664 | [70,670](witnesses/d1092.npz) | +6 | 1/33 |
| 1093 | 71,687 | [71,693](witnesses/d1093.npz) | +6 | 1/33 |
| 1094 | 72,711 | [72,717](witnesses/d1094.npz) | +6 | 1/33 |
| 1095 | 73,735 | [73,741](witnesses/d1095.npz) | +6 | 1/33 |
| 1096 | 74,759 | [74,765](witnesses/d1096.npz) | +6 | 1/33 |
| 1097 | 75,783 | [75,789](witnesses/d1097.npz) | +6 | 1/33 |
| 1098 | 76,807 | [76,813](witnesses/d1098.npz) | +6 | 1/33 |
| 1099 | 77,831 | [77,837](witnesses/d1099.npz) | +6 | 1/33 |

### Dimensions 1100-1199

| Dimension | Earlier lines | This work and witness | Gain | Absolute cosine |
| ---: | ---: | ---: | ---: | ---: |
| 1100 | 78,855 | [78,860](witnesses/d1100.npz) | +5 | 1/33 |
| 1101 | 79,879 | [79,884](witnesses/d1101.npz) | +5 | 1/33 |
| 1102 | 80,903 | [80,908](witnesses/d1102.npz) | +5 | 1/33 |
| 1103 | 81,927 | [81,932](witnesses/d1103.npz) | +5 | 1/33 |
| 1104 | 82,951 | [82,956](witnesses/d1104.npz) | +5 | 1/33 |
| 1105 | 83,975 | [83,980](witnesses/d1105.npz) | +5 | 1/33 |
| 1106 | 84,999 | [85,003](witnesses/d1106.npz) | +4 | 1/33 |
| 1107 | 86,023 | [86,027](witnesses/d1107.npz) | +4 | 1/33 |
| 1108 | 87,047 | [87,051](witnesses/d1108.npz) | +4 | 1/33 |
| 1109 | 88,071 | [88,075](witnesses/d1109.npz) | +4 | 1/33 |
| 1110 | 89,095 | [89,099](witnesses/d1110.npz) | +4 | 1/33 |
| 1111 | 90,119 | [90,123](witnesses/d1111.npz) | +4 | 1/33 |
| 1112 | 91,143 | [91,147](witnesses/d1112.npz) | +4 | 1/33 |
| 1113 | 92,167 | [92,171](witnesses/d1113.npz) | +4 | 1/33 |
| 1114 | 93,191 | [93,195](witnesses/d1114.npz) | +4 | 1/33 |
| 1115 | 94,215 | [94,219](witnesses/d1115.npz) | +4 | 1/33 |
| 1116 | 95,239 | [95,243](witnesses/d1116.npz) | +4 | 1/33 |
| 1117 | 96,263 | [96,267](witnesses/d1117.npz) | +4 | 1/33 |
| 1118 | 97,287 | [97,290](witnesses/d1118.npz) | +3 | 1/33 |
| 1119 | 98,311 | [98,314](witnesses/d1119.npz) | +3 | 1/33 |
| 1120 | 99,335 | [99,337](witnesses/d1120.npz) | +2 | 1/33 |
| 1121 | 100,359 | [100,361](witnesses/d1121.npz) | +2 | 1/33 |
| 1122 | 101,383 | [101,385](witnesses/d1122.npz) | +2 | 1/33 |
| 1123 | 102,407 | [102,409](witnesses/d1123.npz) | +2 | 1/33 |
| 1124 | 103,431 | [103,433](witnesses/d1124.npz) | +2 | 1/33 |
| 1125 | 104,455 | [104,457](witnesses/d1125.npz) | +2 | 1/33 |
| 1126 | 105,479 | [105,481](witnesses/d1126.npz) | +2 | 1/33 |
| 1127 | 106,503 | [106,505](witnesses/d1127.npz) | +2 | 1/33 |
| 1128 | 107,527 | [107,529](witnesses/d1128.npz) | +2 | 1/33 |
| 1129 | 108,551 | [108,553](witnesses/d1129.npz) | +2 | 1/33 |
| 1130 | 109,575 | [109,577](witnesses/d1130.npz) | +2 | 1/33 |
| 1131 | 110,599 | [110,601](witnesses/d1131.npz) | +2 | 1/33 |
| 1132 | 111,623 | [111,625](witnesses/d1132.npz) | +2 | 1/33 |
| 1133 | 112,647 | [112,649](witnesses/d1133.npz) | +2 | 1/33 |
| 1134 | 113,671 | [113,673](witnesses/d1134.npz) | +2 | 1/33 |
| 1135 | 114,695 | [114,697](witnesses/d1135.npz) | +2 | 1/33 |
| 1136 | 115,719 | [115,721](witnesses/d1136.npz) | +2 | 1/33 |
| 1137 | 116,743 | [116,745](witnesses/d1137.npz) | +2 | 1/33 |
| 1138 | 117,767 | [117,769](witnesses/d1138.npz) | +2 | 1/33 |
| 1139 | 118,791 | [118,793](witnesses/d1139.npz) | +2 | 1/33 |
| 1140 | 119,815 | [119,817](witnesses/d1140.npz) | +2 | 1/33 |
| 1141 | 120,839 | [120,841](witnesses/d1141.npz) | +2 | 1/33 |
| 1142 | 121,863 | [121,865](witnesses/d1142.npz) | +2 | 1/33 |
| 1143 | 122,887 | [122,889](witnesses/d1143.npz) | +2 | 1/33 |
| 1144 | 123,911 | [123,913](witnesses/d1144.npz) | +2 | 1/33 |
| 1145 | 124,935 | [124,937](witnesses/d1145.npz) | +2 | 1/33 |
| 1146 | 125,959 | [125,961](witnesses/d1146.npz) | +2 | 1/33 |
| 1147 | 126,983 | [126,985](witnesses/d1147.npz) | +2 | 1/33 |
| 1148 | 128,007 | [128,009](witnesses/d1148.npz) | +2 | 1/33 |
| 1149 | 129,031 | [129,033](witnesses/d1149.npz) | +2 | 1/33 |
| 1150 | 130,055 | [130,057](witnesses/d1150.npz) | +2 | 1/33 |
| 1151 | 131,079 | [131,081](witnesses/d1151.npz) | +2 | 1/33 |
| 1152 | 132,103 | [132,105](witnesses/d1152.npz) | +2 | 1/33 |
| 1153 | 133,127 | [133,129](witnesses/d1153.npz) | +2 | 1/33 |
| 1154 | 134,152 | [134,154](witnesses/d1154.npz) | +2 | 1/33 |
| 1155 | 135,175 | [135,177](witnesses/d1155.npz) | +2 | 1/33 |
| 1156 | 136,199 | [136,201](witnesses/d1156.npz) | +2 | 1/33 |
| 1157 | 137,223 | [137,225](witnesses/d1157.npz) | +2 | 1/33 |
| 1158 | 138,247 | [138,249](witnesses/d1158.npz) | +2 | 1/33 |
| 1159 | 139,271 | [139,273](witnesses/d1159.npz) | +2 | 1/33 |
| 1160 | 140,295 | [140,297](witnesses/d1160.npz) | +2 | 1/33 |
| 1161 | 141,319 | [141,321](witnesses/d1161.npz) | +2 | 1/33 |
| 1162 | 142,343 | [142,345](witnesses/d1162.npz) | +2 | 1/33 |
| 1163 | 143,367 | [143,369](witnesses/d1163.npz) | +2 | 1/33 |
| 1164 | 144,391 | [144,393](witnesses/d1164.npz) | +2 | 1/33 |
| 1165 | 145,415 | [145,417](witnesses/d1165.npz) | +2 | 1/33 |
| 1166 | 146,439 | [146,441](witnesses/d1166.npz) | +2 | 1/33 |
| 1167 | 147,463 | [147,465](witnesses/d1167.npz) | +2 | 1/33 |
| 1168 | 148,487 | [148,489](witnesses/d1168.npz) | +2 | 1/33 |
| 1169 | 149,511 | [149,513](witnesses/d1169.npz) | +2 | 1/33 |
| 1170 | 150,535 | [150,537](witnesses/d1170.npz) | +2 | 1/33 |
| 1171 | 151,559 | [151,561](witnesses/d1171.npz) | +2 | 1/33 |
| 1172 | 152,583 | [152,585](witnesses/d1172.npz) | +2 | 1/33 |
| 1173 | 153,607 | [153,609](witnesses/d1173.npz) | +2 | 1/33 |
| 1174 | 154,631 | [154,633](witnesses/d1174.npz) | +2 | 1/33 |
| 1175 | 155,655 | [155,657](witnesses/d1175.npz) | +2 | 1/33 |
| 1176 | 156,679 | [156,681](witnesses/d1176.npz) | +2 | 1/33 |
| 1177 | 157,703 | [157,705](witnesses/d1177.npz) | +2 | 1/33 |
| 1178 | 158,727 | [158,729](witnesses/d1178.npz) | +2 | 1/33 |
| 1179 | 159,751 | [159,753](witnesses/d1179.npz) | +2 | 1/33 |
| 1180 | 160,775 | [160,777](witnesses/d1180.npz) | +2 | 1/33 |
| 1181 | 161,799 | [161,801](witnesses/d1181.npz) | +2 | 1/33 |
| 1182 | 162,823 | [162,825](witnesses/d1182.npz) | +2 | 1/33 |
| 1183 | 163,847 | [163,849](witnesses/d1183.npz) | +2 | 1/33 |
| 1184 | 164,871 | [164,873](witnesses/d1184.npz) | +2 | 1/33 |
| 1185 | 165,895 | [165,897](witnesses/d1185.npz) | +2 | 1/33 |
| 1186 | 166,919 | [166,921](witnesses/d1186.npz) | +2 | 1/33 |
| 1187 | 167,943 | [167,945](witnesses/d1187.npz) | +2 | 1/33 |
| 1188 | 168,967 | [168,969](witnesses/d1188.npz) | +2 | 1/33 |
| 1189 | 169,991 | [169,993](witnesses/d1189.npz) | +2 | 1/33 |
| 1190 | 171,015 | [171,017](witnesses/d1190.npz) | +2 | 1/33 |
| 1191 | 172,039 | [172,041](witnesses/d1191.npz) | +2 | 1/33 |
| 1192 | 173,063 | [173,065](witnesses/d1192.npz) | +2 | 1/33 |
| 1193 | 174,087 | [174,089](witnesses/d1193.npz) | +2 | 1/33 |
| 1194 | 175,111 | [175,113](witnesses/d1194.npz) | +2 | 1/33 |
| 1195 | 176,135 | [176,137](witnesses/d1195.npz) | +2 | 1/33 |
| 1196 | 177,159 | [177,161](witnesses/d1196.npz) | +2 | 1/33 |
| 1197 | 178,183 | [178,185](witnesses/d1197.npz) | +2 | 1/33 |
| 1198 | 179,207 | [179,209](witnesses/d1198.npz) | +2 | 1/33 |
| 1199 | 180,231 | [180,233](witnesses/d1199.npz) | +2 | 1/33 |

### Dimensions 1200-1267

| Dimension | Earlier lines | This work and witness | Gain | Absolute cosine |
| ---: | ---: | ---: | ---: | ---: |
| 1200 | 181,255 | [181,257](witnesses/d1200.npz) | +2 | 1/33 |
| 1201 | 182,279 | [182,281](witnesses/d1201.npz) | +2 | 1/33 |
| 1202 | 183,303 | [183,305](witnesses/d1202.npz) | +2 | 1/33 |
| 1203 | 184,327 | [184,329](witnesses/d1203.npz) | +2 | 1/33 |
| 1236 | 218,117 | [218,118](witnesses/d1236.npz) | +1 | 1/33 |
| 1237 | 219,141 | [219,142](witnesses/d1237.npz) | +1 | 1/33 |
| 1238 | 220,165 | [220,166](witnesses/d1238.npz) | +1 | 1/33 |
| 1239 | 221,189 | [221,190](witnesses/d1239.npz) | +1 | 1/33 |
| 1265 | 247,811 | [247,813](witnesses/d1265.npz) | +2 | 1/33 |
| 1266 | 248,835 | [248,837](witnesses/d1266.npz) | +2 | 1/33 |
| 1267 | 249,859 | [249,861](witnesses/d1267.npz) | +2 | 1/33 |

### Dimensions 4360-4432

| Dimension | Earlier lines | This work and witness | Gain | Absolute cosine |
| ---: | ---: | ---: | ---: | ---: |
| 4360 | 1,085,451 | [1,085,455](witnesses/d4360.npz) | +4 | 1/65 |
| 4361 | 1,089,547 | [1,089,551](witnesses/d4361.npz) | +4 | 1/65 |
| 4362 | 1,093,643 | [1,093,647](witnesses/d4362.npz) | +4 | 1/65 |
| 4363 | 1,097,739 | [1,097,743](witnesses/d4363.npz) | +4 | 1/65 |
| 4364 | 1,101,835 | [1,101,839](witnesses/d4364.npz) | +4 | 1/65 |
| 4365 | 1,105,931 | [1,105,935](witnesses/d4365.npz) | +4 | 1/65 |
| 4366 | 1,110,027 | [1,110,031](witnesses/d4366.npz) | +4 | 1/65 |
| 4367 | 1,114,123 | [1,114,127](witnesses/d4367.npz) | +4 | 1/65 |
| 4368 | 1,118,219 | [1,118,223](witnesses/d4368.npz) | +4 | 1/65 |
| 4369 | 1,122,315 | [1,122,319](witnesses/d4369.npz) | +4 | 1/65 |
| 4370 | 1,126,411 | [1,126,415](witnesses/d4370.npz) | +4 | 1/65 |
| 4371 | 1,130,507 | [1,130,511](witnesses/d4371.npz) | +4 | 1/65 |
| 4372 | 1,134,603 | [1,134,607](witnesses/d4372.npz) | +4 | 1/65 |
| 4373 | 1,138,699 | [1,138,703](witnesses/d4373.npz) | +4 | 1/65 |
| 4374 | 1,142,795 | [1,142,799](witnesses/d4374.npz) | +4 | 1/65 |
| 4375 | 1,146,891 | [1,146,895](witnesses/d4375.npz) | +4 | 1/65 |
| 4376 | 1,150,987 | [1,150,991](witnesses/d4376.npz) | +4 | 1/65 |
| 4377 | 1,155,083 | [1,155,087](witnesses/d4377.npz) | +4 | 1/65 |
| 4378 | 1,159,179 | [1,159,183](witnesses/d4378.npz) | +4 | 1/65 |
| 4379 | 1,163,275 | [1,163,279](witnesses/d4379.npz) | +4 | 1/65 |
| 4380 | 1,167,371 | [1,167,375](witnesses/d4380.npz) | +4 | 1/65 |
| 4381 | 1,171,467 | [1,171,471](witnesses/d4381.npz) | +4 | 1/65 |
| 4382 | 1,175,563 | [1,175,567](witnesses/d4382.npz) | +4 | 1/65 |
| 4383 | 1,179,659 | [1,179,663](witnesses/d4383.npz) | +4 | 1/65 |
| 4384 | 1,183,755 | [1,183,759](witnesses/d4384.npz) | +4 | 1/65 |
| 4385 | 1,187,851 | [1,187,855](witnesses/d4385.npz) | +4 | 1/65 |
| 4386 | 1,191,947 | [1,191,951](witnesses/d4386.npz) | +4 | 1/65 |
| 4387 | 1,196,043 | [1,196,047](witnesses/d4387.npz) | +4 | 1/65 |
| 4388 | 1,200,139 | [1,200,143](witnesses/d4388.npz) | +4 | 1/65 |
| 4389 | 1,204,235 | [1,204,239](witnesses/d4389.npz) | +4 | 1/65 |
| 4390 | 1,208,331 | [1,208,335](witnesses/d4390.npz) | +4 | 1/65 |
| 4391 | 1,212,427 | [1,212,431](witnesses/d4391.npz) | +4 | 1/65 |
| 4392 | 1,216,523 | [1,216,527](witnesses/d4392.npz) | +4 | 1/65 |
| 4393 | 1,220,619 | [1,220,623](witnesses/d4393.npz) | +4 | 1/65 |
| 4394 | 1,224,715 | [1,224,719](witnesses/d4394.npz) | +4 | 1/65 |
| 4395 | 1,228,811 | [1,228,815](witnesses/d4395.npz) | +4 | 1/65 |
| 4396 | 1,232,907 | [1,232,911](witnesses/d4396.npz) | +4 | 1/65 |
| 4397 | 1,237,003 | [1,237,007](witnesses/d4397.npz) | +4 | 1/65 |
| 4398 | 1,241,099 | [1,241,103](witnesses/d4398.npz) | +4 | 1/65 |
| 4399 | 1,245,195 | [1,245,199](witnesses/d4399.npz) | +4 | 1/65 |
| 4400 | 1,249,291 | [1,249,295](witnesses/d4400.npz) | +4 | 1/65 |
| 4401 | 1,253,387 | [1,253,391](witnesses/d4401.npz) | +4 | 1/65 |
| 4402 | 1,257,483 | [1,257,487](witnesses/d4402.npz) | +4 | 1/65 |
| 4403 | 1,261,579 | [1,261,583](witnesses/d4403.npz) | +4 | 1/65 |
| 4404 | 1,265,675 | [1,265,679](witnesses/d4404.npz) | +4 | 1/65 |
| 4405 | 1,269,771 | [1,269,775](witnesses/d4405.npz) | +4 | 1/65 |
| 4406 | 1,273,867 | [1,273,871](witnesses/d4406.npz) | +4 | 1/65 |
| 4407 | 1,277,963 | [1,277,967](witnesses/d4407.npz) | +4 | 1/65 |
| 4408 | 1,282,059 | [1,282,063](witnesses/d4408.npz) | +4 | 1/65 |
| 4409 | 1,286,155 | [1,286,159](witnesses/d4409.npz) | +4 | 1/65 |
| 4410 | 1,290,251 | [1,290,255](witnesses/d4410.npz) | +4 | 1/65 |
| 4411 | 1,294,347 | [1,294,351](witnesses/d4411.npz) | +4 | 1/65 |
| 4412 | 1,298,443 | [1,298,447](witnesses/d4412.npz) | +4 | 1/65 |
| 4413 | 1,302,539 | [1,302,543](witnesses/d4413.npz) | +4 | 1/65 |
| 4414 | 1,306,635 | [1,306,639](witnesses/d4414.npz) | +4 | 1/65 |
| 4415 | 1,310,731 | [1,310,735](witnesses/d4415.npz) | +4 | 1/65 |
| 4416 | 1,314,827 | [1,314,831](witnesses/d4416.npz) | +4 | 1/65 |
| 4417 | 1,318,923 | [1,318,927](witnesses/d4417.npz) | +4 | 1/65 |
| 4418 | 1,323,019 | [1,323,023](witnesses/d4418.npz) | +4 | 1/65 |
| 4419 | 1,327,115 | [1,327,119](witnesses/d4419.npz) | +4 | 1/65 |
| 4420 | 1,331,211 | [1,331,215](witnesses/d4420.npz) | +4 | 1/65 |
| 4421 | 1,335,307 | [1,335,311](witnesses/d4421.npz) | +4 | 1/65 |
| 4422 | 1,339,403 | [1,339,407](witnesses/d4422.npz) | +4 | 1/65 |
| 4423 | 1,343,499 | [1,343,503](witnesses/d4423.npz) | +4 | 1/65 |
| 4424 | 1,347,595 | [1,347,599](witnesses/d4424.npz) | +4 | 1/65 |
| 4425 | 1,351,691 | [1,351,695](witnesses/d4425.npz) | +4 | 1/65 |
| 4426 | 1,355,787 | [1,355,791](witnesses/d4426.npz) | +4 | 1/65 |
| 4427 | 1,359,883 | [1,359,887](witnesses/d4427.npz) | +4 | 1/65 |
| 4428 | 1,363,979 | [1,363,983](witnesses/d4428.npz) | +4 | 1/65 |
| 4429 | 1,368,075 | [1,368,079](witnesses/d4429.npz) | +4 | 1/65 |
| 4430 | 1,372,171 | [1,372,175](witnesses/d4430.npz) | +4 | 1/65 |
| 4431 | 1,376,267 | [1,376,271](witnesses/d4431.npz) | +4 | 1/65 |
| 4432 | 1,380,363 | [1,380,367](witnesses/d4432.npz) | +4 | 1/65 |

### Dimensions 4689-4708

| Dimension | Earlier lines | This work and witness | Gain | Absolute cosine |
| ---: | ---: | ---: | ---: | ---: |
| 4689 | 2,433,031 | [2,433,035](witnesses/d4689.npz) | +4 | 1/65 |
| 4690 | 2,437,127 | [2,437,131](witnesses/d4690.npz) | +4 | 1/65 |
| 4691 | 2,441,223 | [2,441,227](witnesses/d4691.npz) | +4 | 1/65 |
| 4692 | 2,445,319 | [2,445,323](witnesses/d4692.npz) | +4 | 1/65 |
| 4693 | 2,449,415 | [2,449,419](witnesses/d4693.npz) | +4 | 1/65 |
| 4694 | 2,453,511 | [2,453,515](witnesses/d4694.npz) | +4 | 1/65 |
| 4695 | 2,457,607 | [2,457,611](witnesses/d4695.npz) | +4 | 1/65 |
| 4696 | 2,461,703 | [2,461,707](witnesses/d4696.npz) | +4 | 1/65 |
| 4697 | 2,465,799 | [2,465,803](witnesses/d4697.npz) | +4 | 1/65 |
| 4698 | 2,469,895 | [2,469,899](witnesses/d4698.npz) | +4 | 1/65 |
| 4699 | 2,473,991 | [2,473,995](witnesses/d4699.npz) | +4 | 1/65 |
| 4700 | 2,478,087 | [2,478,091](witnesses/d4700.npz) | +4 | 1/65 |
| 4701 | 2,482,183 | [2,482,187](witnesses/d4701.npz) | +4 | 1/65 |
| 4702 | 2,486,279 | [2,486,283](witnesses/d4702.npz) | +4 | 1/65 |
| 4703 | 2,490,375 | [2,490,379](witnesses/d4703.npz) | +4 | 1/65 |
| 4704 | 2,494,471 | [2,494,475](witnesses/d4704.npz) | +4 | 1/65 |
| 4705 | 2,498,567 | [2,498,571](witnesses/d4705.npz) | +4 | 1/65 |
| 4706 | 2,502,663 | [2,502,667](witnesses/d4706.npz) | +4 | 1/65 |
| 4707 | 2,506,759 | [2,506,763](witnesses/d4707.npz) | +4 | 1/65 |
| 4708 | 2,510,855 | [2,510,859](witnesses/d4708.npz) | +4 | 1/65 |

## Sign construction and repair

The `extremal` sign environment checks `G = I + alpha*S` exactly. The policy
builds a new row sign by sign, then commits it, removes a line, or stops. The
angle, ambient dimension, capacity and charged horizon are part of the task.
An improvement within a fixed-angle search is not a free-angle optimum.

For fresh training, the six evaluation revisions and the round-800 checks, see [the geometry guide](../../docs/geometry.md). For downloads, the CPU consistency check, SFT merge and GPU evaluation, follow the [inference guide](../../docs/inference.md#equiangular-lines). The [release manifest](release.json) pins both Hub revisions, including the separate evaluation bank.

The Hub dataset supplies `gemma4_equiangular/sft/` (actions and their
trajectories) and `gemma4_equiangular/repair_cycles/` (multi-stage teacher
trajectories). Both have train and validation splits. Use
`llmcosolver.equiangular_jammed:environment` and `evaluation_splits: ["validation"]`
for the SFT data. Keep the two partitions and source geometry IDs intact.
Use `python -m llmcosolver.supervised_sft --help` for the config entry point.

`run_sft.py`, `run_rl.py` and `run_jammed.py` are launchers for an existing
allocation. The [review dataset](https://huggingface.co/datasets/rl-bandit-lab/extremal/tree/publication-review-20261213/gemma4_equiangular/probes) includes the probe bank for the historical RL evaluator. You can also [verify the saved results on CPU](../../docs/inference.md#equiangular-certificates).
Install the GPU stack from `requirements-gpu.txt` in a new environment on a
CUDA 13-compatible host. The updated stack is not a bitwise replay of the
historical CUDA 12.9 experiment.
