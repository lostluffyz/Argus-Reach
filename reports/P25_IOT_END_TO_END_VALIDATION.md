# P25 Integrated Care IoT End-to-End Validation

## 1. Measured Local HTTP Delivery (All 9 Patient Request Types)

- Tested end-to-end across all 3 pages of `reach3` (`Food`, `Water`, `Washroom`, `Medicine`, `Pain`, `Help`, `Yes`, `No`, `Family`) using `LocalIoTStateStore(session_mode="demo")` + `CaregiverDashboardServer(host="127.0.0.1")`:
  - **Requests delivered, fetched via `/api/state`, and acknowledged via `/api/requests/<id>/ack`:** `9 / 9`
  - **Median end-to-end latency:** `3.39 ms`
  - **Max end-to-end latency:** `23.66 ms` (well below `< 1000 ms` target)
- Navigation (`Next`, `Home`) verified to generate **0** caregiver notifications.
- `demo` mode starts with an empty active notification list; `care.js` limits recent notification cards to 4 (`latestRequests.slice(0, 4)`).

## 2. Validation Status

- **Automated IoT & Session Tests:** Passed (`test_p23_1_reach.py`, `test_p25_reliability.py`).
- **Live Smartphone Browser Walkthrough:** **LIVE VALIDATION PENDING** — awaiting operator live smartphone check during Assist session.
