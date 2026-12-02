# Private 5G RF Mapper – Cloud Deployment Package

This Streamlit application is prepared for deployment through GitHub + Streamlit Community Cloud.

## Supported uploads
- Gyokov Pro tab-separated `.txt`
- `.csv`
- `.xlsx` / `.xls`

Gyokov RF mapping used by the dashboard:
- `Level` → RSRP
- `LTERSSI` → RSSI
- `Qual` → RSRQ
- `SNR` → SINR
- GPS: `Latitude`, `Longitude`

## Deploy
1. Create a GitHub repository. For private-network work, keep the repository private unless the source code is approved for public release.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. Sign in at https://share.streamlit.io using GitHub.
4. Select **Create app**, choose the repository and branch, and set the main file path to `app.py`.
5. Deploy. Streamlit will provide a `*.streamlit.app` URL.
6. Configure app visibility under the app's **Settings → Sharing**. A public app can be opened by anyone with the URL; a private app requires invited viewers to sign in.

## Important data handling
- Do not commit drive-test TXT/CSV/Excel data, subscriber identifiers, credentials, site security details, or confidential network information to GitHub.
- This hosted app processes uploaded files on the cloud host. Treat uploaded drive-test data as leaving the phone/laptop and being sent to the hosting service.
- This cloud version requires internet connectivity to open the URL. The default OpenStreetMap basemap also requires internet access. It is not a fully offline replacement for the Android APK.
- Streamlit Community Cloud's local filesystem is not a durable database. This app currently processes the uploaded dataset during the app session and provides exports; it is not a central permanent multi-user data store.
