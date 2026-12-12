# Deploy this app on Streamlit Community Cloud

1. Create a GitHub repository (public is simplest for a first deployment).
2. Upload the contents of this folder to the top level of the repository. `app.py` and `requirements.txt` should be visible on the repository's main page.
3. Open https://share.streamlit.io/ and sign in.
4. Connect/authorize your GitHub account if asked.
5. Choose **Create app** → **Yup, I have an app**.
6. Select your repository and branch (`main`). Set **Main file path** to `app.py`.
7. Optionally choose an app URL, then click **Deploy**.
8. If deployment fails, open the app's **Manage app** / logs view and copy the error message for troubleshooting.

The app is an educational prototype. The NDW live feed parser is best-effort and must be checked against the selected measurement site's metadata. WLO scenario growth inputs are illustrative placeholders and should be replaced with values derived for the assignment.
