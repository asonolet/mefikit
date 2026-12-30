# Time series

*Figures use PyVista and matplotlib; verbose plotting boilerplate is omitted.*

A transient simulation produces fields at successive times or iterations on the same
mesh. `UMesh.time_series` groups those fields under a common **base name** and exposes
them through a time-aware API, while each sample remains an ordinary mesh field. This
notebook follows a temperature field `T` on a 2D plate through creation, lookup,
editing, interpolation and integration.


```python
import numpy as np

import mefikit as mf
```

## Creating a time series

A time series is a set of fields sharing a common **base name**, each sample stored as a
field named `"<base>_step_<n>_time_<t>"` (optionally suffixed with `"_substep_<s>"`).
Step labels are sparse persistent identifiers: they are allocated automatically
(`max + 1`) or passed explicitly, and are never renumbered. Timestamps must be
non-decreasing; equal timestamps are allowed.

Let us build a 2D plate and add three snapshots of a temperature field. Inside `add`,
the expression `mf.T` refers to the sample time, while `mf.X` and `mf.Y` are the cell
coordinates. The temperature rises with time and forms a smooth hot spot at the centre
of the plate.


```python
x = np.linspace(0.0, 1.0, 41)
y = np.linspace(0.0, 1.0, 21)
mesh = mf.build_cmesh(x, y)

temperature = 20.0 + 30.0 * mf.T + 25.0 * (np.pi * mf.X).sin() * (np.pi * mf.Y).sin()
s = mesh.time_series["T"]
for t in (0.0, 0.5, 1.0):
    s.add(temperature, time=t)
```



![png](time_series_files/time_series_5_0.png)



Each `add` call returns a `FieldRef`; the samples are stored as ordinary fields, here
`T_step_0_time_0`, `T_step_1_time_0.5` and `T_step_2_time_1`. `mesh.time_series` is a
typed view over those fields.


```python
mesh.time_series
```




    TimeSeriesMapping(["T"])




```python
mesh.fields.keys()  # the same data, seen as raw steps
```




    ['T_step_0_time_0', 'T_step_1_time_0.5', 'T_step_2_time_1']



## Step access

`mesh.time_series` maps base names to `TimeSeries` handles. A handle knows its base,
the dimension it lives on, and its ordered samples. There are three distinct access
axes:

- `s[i]` uses a dense chronological index;
- `s.at(step, substep=None)` looks up a sparse persistent `(step, substep)` identity,
  and `s.index(step)` converts a label back to its current position;
- `s.at_time(t)` and `s.nearest(t)` select by physical time.

Each sample carries both a persistent step label and a timestamp:


```python
s.base, s.dim()
```




    ('T', 2)




```python
s.steps(), s.times()
```




    ([0, 1, 2], [0.0, 0.5, 1.0])





![png](time_series_files/time_series_12_0.png)



`at_time` requires an exact timestamp while `nearest` rounds to the closest one; here
`nearest(0.7)` selects the sample at `t = 0.5`. Spatial means are shown below to keep
the outputs compact:


```python
s.at(0).name, s.at_time(0.5).name, s.nearest(0.7).name, s.latest().name
```




    ('T_step_0_time_0',
     'T_step_1_time_0.5',
     'T_step_1_time_0.5',
     'T_step_2_time_1')




```python
s.at(0).mean(), s.at_time(0.5).mean(), s.nearest(0.7).mean(), s.latest().mean()
```




    (30.145149847205968, 45.145149847205964, 45.145149847205964, 60.14514984720596)



Dense positions and persistent labels are independent. Float indexing is rejected:
time-based lookups go through `at_time()` or `nearest()`.


```python
s[1].name, s.at(1).name, s.index(1), s.nearest(0.9).name
```




    ('T_step_1_time_0.5', 'T_step_1_time_0.5', 1, 'T_step_2_time_1')



`TimeSeries` also supports the usual collection protocol.


```python
list(s)  # FieldRefs in chronological order
```




    [FieldRef("T_step_0_time_0"),
     FieldRef("T_step_1_time_0.5"),
     FieldRef("T_step_2_time_1")]




```python
s.items()  # (step, time, FieldRef) triples, chronological
```




    [(0, 0.0, FieldRef("T_step_0_time_0")),
     (1, 0.5, FieldRef("T_step_1_time_0.5")),
     (2, 1.0, FieldRef("T_step_2_time_1"))]




```python
len(s), 1 in s, 7 in s, s
```




    (3, True, False, TimeSeries('T', dim=2) {0:0, 1:0.5, 2:1})



## Growing a series

`add` appends a new sample at a non-decreasing time and returns its `FieldRef`. By
default it allocates the next persistent label (`max step + 1`); `step=` and `substep=`
accept explicit labels. Values accept the same inputs as `fields`: scalars, arrays,
per-block dicts and field expressions. Let us append a fourth snapshot at `t = 1.5`:


```python
s.add(temperature, time=1.5)
```




    FieldRef("T_step_3_time_1.5")




```python
s.times(), s.at(3).step, s.at(3).mean()
```




    ([0.0, 0.5, 1.0, 1.5], 3, 75.14514984720594)





![png](time_series_files/time_series_25_0.png)



## Ordered operations

`append`, `prepend`, `insert` and `slice` keep time ordered non-decreasingly
(constant times are allowed). Step labels are stable sparse identifiers: they are not
renumbered when samples are inserted or removed; `s[i]` is always the dense
chronological position, `s.at(step)` is the label lookup (and `s.index(step)` the
reverse), and `insert` places the new sample chronologically at the given time with an
optional explicit `step`/`substep`.

Let us build a small scalar series out of order:


```python
ordered = mesh.time_series["S"]
ordered.append(1.0, time=0.0)
ordered.append(2.0, time=1.0)
ordered.prepend(3.0, time=-1.0)
ordered.insert(0.5, 4.0)
ordered.times(), ordered.steps()
```




    ([-1.0, 0.0, 0.5, 1.0], [2, 0, 3, 1])




```python
early = ordered.slice("S_early", start=0.0, end=0.5)
early.times(), early.steps()
```




    ([0.0, 0.5], [0, 3])





![png](time_series_files/time_series_29_0.png)



The shaded interval shows the `S_early` slice (`0 <= t <= 0.5`); its samples keep
their original labels. Samples can be removed by label (`remove`), positional index
(`del s[i]`) or popped from either end:


```python
removed = ordered.pop_back()
ordered.remove(3)
removed["QUAD4"].mean(), ordered.times(), ordered.steps()
```




    (np.float64(2.0), [-1.0, 0.0], [2, 0])




```python
ordered[0].step, ordered.at(0).time, ordered.index(0)
```




    (2, 0.0, 1)



## Time interpolation, integration and initialization

`interpolate(t)` returns a lazy `Field` (linear by default, or `method="nearest"` /
`"previous"`, with `extrapolate="clamp"` or error outside the range).
`integral(start, end)` and `mean(start, end)` integrate the piecewise-linear series
over time; arbitrary endpoint times are interpolated. `init(times, value)` replaces a
series at explicit timestamps, and expressions can use the time symbol `mf.T` wherever
a time context exists (`init` and time-series append/insert operations).


```python
thermal = mesh.time_series["thermal"]
thermal.init([0.0, 1.0, 2.0], mf.T * 10.0 + 20.0 + mf.X, start_step=5)
thermal.times(), thermal.steps(), thermal.substeps()
```




    ([0.0, 1.0, 2.0], [5, 6, 7], [None, None, None])




```python
mesh.fields["thermal_mid"] = thermal.interpolate(0.5)
mesh.fields["thermal_avg"] = thermal.mean(0.0, 2.0)
mesh.fields["thermal_int"] = thermal.integral(0.0, 2.0)
(
    mesh.fields["thermal_mid"].mean(),
    mesh.fields["thermal_avg"].mean(),
    mesh.fields["thermal_int"].mean(),
)
```




    (25.5, 30.5, 61.0)



The curve below tracks the mesh-average temperature over time. The shaded area is
`integral(0, 2)`, the dashed line is `mean(0, 2)`, and the red point is
`interpolate(0.5)`.



![png](time_series_files/time_series_37_0.png)



The integral equals the mean multiplied by the `0..2` duration, and the interpolated
sample lies on the segment between its two neighbouring steps.

## Mutating steps

Timestamps can be rewritten in place subject to chronological order, and samples can be
removed by label (`remove`), positional index (`del s[i]`) or popped.


```python
s.set_time(0, -0.1)  # re-stamp step 0
s.times()
```




    [-0.1, 0.5, 1.0, 1.5]




```python
s.remove(1)
s.steps(), s.times()
```




    ([0, 2, 3], [-0.1, 1.0, 1.5])



`del s[i]` removes by positional index; use `s.remove(step)` for label-based
removal.


```python
del s[2]  # positional index -> removes last step
s.steps(), s.times()
```




    ([0, 2], [-0.1, 1.0])



## Renaming a series

Renaming moves every sample to a new base name, and the handle follows.


```python
s.rename("Temperature")
s.base
```




    'Temperature'




```python
mesh.time_series
```




    TimeSeriesMapping(["S", "S_early", "Temperature", "thermal"])




```python
sorted(mesh.fields.keys())
```




    ['S_early_step_0_time_0',
     'S_early_step_3_time_0.5',
     'S_step_0_time_0',
     'S_step_2_time_-1',
     'Temperature_step_0_time_-0.1',
     'Temperature_step_2_time_1',
     'thermal_avg',
     'thermal_int',
     'thermal_mid',
     'thermal_step_5_time_0',
     'thermal_step_6_time_1',
     'thermal_step_7_time_2']



## Coexisting with plain fields

Static, non-stepped fields live alongside the series and are untouched by any of the
time-series helpers.


```python
mesh.fields["steady"] = 3.0
sorted(mesh.fields.keys())
```




    ['S_early_step_0_time_0',
     'S_early_step_3_time_0.5',
     'S_step_0_time_0',
     'S_step_2_time_-1',
     'Temperature_step_0_time_-0.1',
     'Temperature_step_2_time_1',
     'steady',
     'thermal_avg',
     'thermal_int',
     'thermal_mid',
     'thermal_step_5_time_0',
     'thermal_step_6_time_1',
     'thermal_step_7_time_2']



## Limitations

Time series are a light naming scheme over ordinary fields: each sample is a separate
field rather than a dedicated temporal mesh object, and mefikit is not a solver or a
time-stepping engine. Standard I/O maps the series to each format's temporal layout;
MED iteration (`NDT`) maps to `step` and varying sub-iteration (`NOR`) to the optional
`substep`. See the [input/output notebook](./input_output.md) for reading and writing
series in MED, CGNS and VTKHDF files.
