# MindCare Frontend

React/Vite frontend with a local Express API server and SQLite persistence.

## Run Locally

**Prerequisites:**  Node.js


1. Install dependencies:
   `npm install`
2. Set the `GEMINI_API_KEY` in [.env.local](.env.local) to your Gemini API key
3. Run the app:
   `npm run dev`

The Express/Vite server serves the frontend and local API routes together at `http://localhost:3000` by default. Set `PORT` to use a different port.

## Student accounts

Student sign-in uses local scrypt password hashes and signed bearer sessions. To enroll an existing student profile, configure a strong `MINDCARE_STUDENT_ENROLLMENT_KEY` in the server environment. An authenticated counsellor assigned to that student can request a single-use invitation from `POST /api/v1/auth/student-invite` with `{ "studentId": "...", "adminKey": "..." }`. Deliver the returned `enrollmentKey` to that student privately; it expires after 24 hours. Do not expose the administration key in the browser or share invitation codes.
