const form = document.getElementById("loginForm");
const token = document.getElementById("tok");
const error = document.getElementById("err");
form.addEventListener("submit", async event => {
  event.preventDefault();
  const button = form.querySelector("button");
  if (button.disabled) return;
  const label = button.innerHTML;
  button.disabled = true;
  button.textContent = "Signing in…";
  error.textContent = "";
  token.removeAttribute("aria-invalid");
  try {
    const response = await fetch("/login", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({token: token.value}),
      signal: AbortSignal.timeout(5000),
    });
    if (response.ok) {
      location.replace("/");
      return;
    }
    if (response.status === 401) {
      error.textContent = "Invalid token. Check it with the operator and try again.";
      token.setAttribute("aria-invalid", "true");
      token.focus();
      token.select();
    } else {
      error.textContent = "Sign-in failed. Try again.";
    }
  } catch {
    error.textContent = "Care is unreachable. Check the connection and try again.";
  } finally {
    button.disabled = false;
    button.innerHTML = label;
  }
});
