# Meter specification (Family B)

This is the contract between the renderer, the verifier, the answer key and the tests. Code that disagrees with this file is wrong.

## 1. State and notation

- A meter has `n` dials, `n` in {4, 5}. Dial `k` sits at place value `10^k`. `k = 0` is the rightmost (units) dial. `k = n-1` is the leftmost.
- The meter state is a real number `V` with `0 <= V < 10^n`. The renderer stores it as an integer count of 1e-4 units so that all digit arithmetic is exact. `V` is the only source of truth.
- The reading is `R = floor(V)`. The true digit of dial `k` is `d_k = floor(V / 10^k) mod 10`. `R = sum_k d_k * 10^k`.

## 2. Dial position

```
p_k = (V / 10^k) mod 10          in [0, 10)
```

`p_k` is a continuous position in digit units. It satisfies `p_k = d_k + p_{k-1}/10` for `k >= 1`, and `p_0 = V mod 10`.

## 3. Angle and direction

Angles are measured clockwise from 12 o'clock, in degrees. One digit step is 36 degrees.

| Dial | Rotation | Pointer screen angle | Digit labels |
|---|---|---|---|
| k even (k = 0 is rightmost) | clockwise | `theta = 36 * e_k` | digit n at `36 n` degrees, running clockwise |
| k odd | counter-clockwise | `theta = -36 * e_k` | digit n at `-36 n` degrees, running counter-clockwise |

So the rightmost dial is clockwise and directions alternate going left. With 5 dials the leftmost dial is clockwise. With 4 dials it is counter-clockwise. The inverse is `e_k = (theta / 36) mod 10` for clockwise dials and `e_k = (-theta / 36) mod 10` for counter-clockwise dials.

## 4. Misalignment (gear lag)

A real meter has gear lag. The pointer of dial `k >= 1` is drawn at the observed position

```
e_k = (p_k + delta_k) mod 10,     delta_0 = 0
```

`delta_k` is in digit units and may be negative. The units dial has no offset, because it is driven directly. The true digit is always `d_k = floor(V / 10^k) mod 10`, independent of `delta_k`. The mean pointer misalignment is a property of the image, not of the reading.

## 5. Carry rule

The plain form, with observed positions:

```
d_0 = floor(e_0)
d_k = round(e_k - e_{k-1} / 10) mod 10        (k >= 1)
```

This follows from `p_k - p_{k-1}/10 = d_k`. Substituting observed positions gives `e_k - e_{k-1}/10 = d_k + delta_k - delta_{k-1}/10`. The rounding recovers `d_k` while that error stays below 0.5.

**Wrap problem.** `e_{k-1}` is an angle, so it lives on a circle. When the lower dial sits just before a carry (`p_{k-1}` close to 10) and its `delta` pushes the pointer across the 12 o'clock mark, `e_{k-1}` reads near 0 instead of near 10. The plain form then subtracts about 0 where it should subtract about 1, and `d_k` is off by one. This is a defect of the plain form, found while building the generator, not of the meter.

**Resolved form (what the verifier uses).** Build the lower position from digits already decided, instead of from the raw lower pointer:

```
q_0 = e_0                                   (units position, delta_0 = 0)
d_0 = floor(e_0)
for k >= 1:
    x_k = (e_k - q_{k-1} / 10) mod 10
    d_k = round(x_k) mod 10
    q_k = d_k + q_{k-1} / 10
```

`q_{k-1}` equals the true `p_{k-1}` whenever the lower digits are right, so `x_k = d_k + delta_k` exactly. The verifier implements the resolved form. The ablation also implements the plain form (`carry_raw`) and the naive form `d_k = floor(e_k)` so the report can show how each fails.

## 6. Decision margin

- Dial 0: `margin_0 = distance from e_0 to the nearest integer`.
- Dial `k >= 1`: `margin_k = 0.5 - |x_k - round(x_k)|` (circular distance on mod 10).

A margin is the distance from the decision boundary. Larger is safer.

## 7. Determinacy rules

An image is determinate only if all of these hold.

1. **Units dial.** `margin_0 >= 0.12`. No lower dial exists to resolve the units pointer, so a pointer within 0.12 of an integer is indeterminate. Reason: `ambiguous_units_dial`.
2. **Offset limit.** `|delta_k| <= 0.10` in the normal slice and `<= 0.30` in the carry-boundary slice. Reason: `delta_out_of_range`.
3. **Decision margin.** `margin_k >= 0.15` for every dial `k >= 1`. Reason: `margin_too_small`.

Interpretation note: the brief gives 0.12 for the units dial and 0.15 for "any dial". Read literally, the 0.15 bound would make 0.12 redundant on dial 0. This spec applies 0.12 to dial 0 and 0.15 to dials `k >= 1`. With `|delta_k| <= 0.30` the margin is `0.5 - |delta_k| >= 0.20`, so rule 3 cannot fire on generator output unless the offset limit is violated. It stays as a guard and as the verifier's own measurement check, where noise can lower the margin.

The same three rules are applied twice. The generator applies them to the true parameters. The verifier applies rule 1 and rule 3 to its measured positions.

## 8. Slices

- **normal**: `V` uniform over `[0, 10^n)`, `delta_k` uniform in `[-0.10, +0.10]` for `k >= 1`.
- **carry_boundary**: pick a dial `k* >= 1` and a side.
  - `past`: all digits below dial `k*` are 0 except the units digit, so `q = p_{k*-1}/10` is small. Offset `delta_{k*} = -(q + u)` with `u` in `[0.04, 0.12]`. The pointer is drawn just below digit `d_{k*}`.
  - `before`: all digits below dial `k*` are 9 except the units digit, so `q` is close to 1. Offset `delta_{k*} = (1 - q) + u`. The pointer is drawn just above digit `d_{k*}`+1.
  - Other dials get normal offsets. `|delta| <= 0.30` everywhere.
  - On this dial the naive reader `floor(e_k)` is wrong by construction. The report measures this from pixels instead of assuming it.

## 9. Answer key fields

`V`, `R`, `d` (indexed by `k`), `deltas`, `e_true` (true observed positions), `slice`, `boundary_dial` and `boundary_side` (carry_boundary only), `naive_digits`, `mirror_digits`, `image_sha256`, `seed`, `units`, `n_dials`.

- `naive_digits[k] = floor(e_true[k]) mod 10`. This is what a per-dial reader would say.
- `mirror_digits`: same as `d` on clockwise dials. On counter-clockwise dials the digit a reader would give if it assumed the dial rotates clockwise, `floor((10 - e_true[k]) mod 10)`. This models the rotation-direction mistake.

All digit lists are indexed by `k` (units first). Left-to-right order is the reverse of the list.

## 10. Image and question hygiene

- PNG with only critical chunks (`IHDR`, `IDAT`, `IEND`). No text chunks.
- Filename is `sha256("dialtrust-meter|<seed>|<index>")[:16]` in hex. It does not depend on `V`.
- `questions.jsonl` contains no key fields. The slice label, seed, `V`, and digits appear only in `answer_key.jsonl`.

## 11. Verifier input and reader assumptions

- `read_meter(image)` receives pixels only. It does not read a manifest or any parameter file.
- It assumes this spec's direction convention (rightmost clockwise, alternating). It does not read digit labels, so it cannot detect a meter that breaks the convention. This is a stated limitation.
- Units text is not read by the verifier.
