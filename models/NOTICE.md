# Third-Party Robot Model Notices & Attribution

The robot description files in this directory are copied or kinematics-stripped
(visual/collision mesh tags removed so MuJoCo/Optik/PyRoki load identical
kinematic chains without external mesh assets) from the following permissively
licensed repositories:

- **`yam.urdf`, `yam.xml`, `yam_kinematics.urdf`, `yam_mjcf_kinematics.xml`**
  - Source: `https://github.com/medra-ai/i2rt` (upstream `i2rt`)
  - License: **MIT License** (`Copyright (c) I2RT Robotics`)

- **`ur3e.urdf`, `ur3e_kinematics.urdf`**
  - Source: `https://github.com/medra-ai/optik` (`crates/optik/tests/data/ur3e.urdf`)
  - License: **MIT OR Apache-2.0** (`Copyright (c) 2023 Kyle Cesare`)
