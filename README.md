# Industrial camera inspection

Python desktop application for camera-based inspection with PLC TCP integration.
The MVS camera SDK is a separate vendor dependency and is not distributed here.

## Setup

On Windows, install Python and the dependencies in `inspection_app/requirements.txt`.
Install the Hikvision MVS SDK separately; place its `MVS` directory next to
`inspection_app`, or configure its runtime environment according to the vendor
instructions. Run `python inspection_app/main.py`.

Run the authentication tests with:

```powershell
python -m unittest discover -s inspection_app/tests -p test_auth.py
```

This repository intentionally excludes device settings, account records,
passwords, logs, recipes, captured images, vendor SDK files, and old releases.
The current desktop application runs without a login; deploying it in an
industrial environment requires an independent security review.
