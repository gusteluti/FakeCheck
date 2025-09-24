export async function classifyText(text) {
  const res = await fetch("http://127.0.0.1:8000/public/classify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });
  if (!res.ok) throw new Error(`API ${res.status}`);
  return res.json();
}
