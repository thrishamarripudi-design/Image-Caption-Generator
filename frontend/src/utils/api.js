// frontend/src/utils/api.js
import axios from "axios";

const api = axios.create({ timeout: 60000 });

export async function generateCaption(file) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await api.post("/api/v1/caption", form);
  return data;
}

export async function fetchHistory(limit = 20) {
  const { data } = await api.get(`/api/v1/history?limit=${limit}`);
  return data;
}
