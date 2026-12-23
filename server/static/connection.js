// Talks to the server. The table lives there under an id kept in this tab, so a refresh or a
// dropped connection finds the same hand again.

const tableId = sessionStorage.table || (sessionStorage.table = Math.random().toString(36).slice(2));
const scheme = location.protocol === "https:" ? "wss" : "ws";
let socket;

export function connect(onState, onLost) {
  socket = new WebSocket(`${scheme}://${location.host}/ws?table=${tableId}`);
  socket.onmessage = (event) => onState(JSON.parse(event.data));
  socket.onclose = () => {
    onLost();
    setTimeout(() => connect(onState, onLost), 1500);
  };
}

export function send(message) {
  if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}
