| model | kind | scene | n | successes | success_rate | wilson_95 | seeds | mean_steps | failures | sha256 |
|---|---|---|---|---|---|---|---|---|---|---|
| proprio | bc | base | 50 | 50 | 1.0 | [0.93, 1.00] | 50000-50049 | 60.4 |  | 5baadf5e3505 |
| proprio | bc | select_light_0 | 50 | 50 | 1.0 | [0.93, 1.00] | 50000-50049 | 62.0 |  | 5baadf5e3505 |
| proprio | bc | select_table_0 | 50 | 50 | 1.0 | [0.93, 1.00] | 50000-50049 | 67.8 |  | 5baadf5e3505 |
| proprio | bc | select_camera_0 | 50 | 0 | 0.0 | [0.00, 0.07] | 50000-50049 | 1000.0 | timeout:50 | 5baadf5e3505 |
| proprio | bc | select_physics_0 | 50 | 50 | 1.0 | [0.93, 1.00] | 50000-50049 | 59.6 |  | 5baadf5e3505 |
| aug_small | bc | base | 50 | 46 | 0.92 | [0.81, 0.97] | 50000-50049 | 150.0 | timeout:4 | adce03b18a81 |
| aug_small | bc | select_light_0 | 50 | 50 | 1.0 | [0.93, 1.00] | 50000-50049 | 68.5 |  | adce03b18a81 |
| aug_small | bc | select_table_0 | 50 | 49 | 0.98 | [0.90, 1.00] | 50000-50049 | 89.5 | timeout:1 | adce03b18a81 |
| aug_small | bc | select_camera_0 | 50 | 30 | 0.6 | [0.46, 0.72] | 50000-50049 | 527.6 | timeout:20 | adce03b18a81 |
| aug_small | bc | select_physics_0 | 50 | 40 | 0.8 | [0.67, 0.89] | 50000-50049 | 258.6 | timeout:10 | adce03b18a81 |
