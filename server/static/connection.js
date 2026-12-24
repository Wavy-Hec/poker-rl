// Talks to the server. The table lives there under an id kept in this tab, so a refresh or a
// dropped connection finds the same hand again.

let tableId = Math.random().toString(36).slice(2);
try {
  tableId = sessionStorage.table ||= tableId;
} catch {} // the browser forbids the page to store anything, so a refresh starts a new table
const scheme = location.protocol === "https:" ? "wss" : "ws";
let socket;

export function connect(onState, onLost) {
  socket = new WebSocket(`${scheme}://${location.host}/ws?table=${tableId}`);
  socket.onmessage = (event) => onState(JSON.parse(event.data));
  socket.onclose = () => {
    onLost("Lost the connection to the table. Trying to get back to it.");
    setTimeout(() => connect(onState, onLost), 1500);
  };
}

export function send(message) {
  if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}
