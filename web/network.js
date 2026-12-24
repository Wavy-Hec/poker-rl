// The bots: small networks, read from files that scripts/export_bots.py wrote.

// bots.json lists them in the order in which they sit down, with the sizes of their layers.
export async function loadBots() {
  const read = async (file) => {
    const answer = await fetch(new URL(`bots/${file}`, import.meta.url));
    if (!answer.ok) throw new Error(`${file} is missing`);
    return answer;
  };
  const list = await (await read("bots.json")).json();
  return Promise.all(list.map(async ({ name, file, layers }) => {
    const numbers = Float32Array.from(new Uint16Array(await (await read(file)).arrayBuffer()), unpack);
    return { name, chances: (sees, legal) => think(numbers, layers, sees, legal) };
  }));
}

// A number is stored in 16 bits: its sign, 5 bits for the power of two and 10 for the digits.
function unpack(bits) {
  const power = (bits >> 10) & 31, digits = (bits & 1023) / 1024;
  const size = power ? (1 + digits) * 2 ** (power - 15) : digits * 2 ** -14; // too small for a power of its own
  return bits >> 15 ? -size : size;
}

// The chance the network gives each move. Every layer multiplies what comes in by its weights and
// adds a bias. The hidden layers squash the result with tanh, and the last one gives each move a
// score, which becomes a chance. Moves that aren't legal get none.
function think(numbers, layers, input, legal) {
  let read = 0;
  const next = (count) => {
    read += count;
    return numbers.subarray(read - count, read);
  };
  let values = input.slice(0, layers[0]); // the first bots were trained without the last number
  for (let l = 1; l < layers.length; l++) {
    const weights = next(layers[l] * values.length), biases = next(layers[l]);
    const sums = Array.from(biases, (bias, unit) =>
      values.reduce((sum, value, i) => sum + value * weights[unit * values.length + i], bias));
    values = l < layers.length - 1 ? sums.map(Math.tanh) : sums;
  }
  // Only the differences between scores matter. Without the highest, exp() can't overflow.
  const highest = Math.max(...values.filter((_, move) => legal[move]));
  const shares = values.map((score, move) => (legal[move] ? Math.exp(score - highest) : 0));
  const total = shares.reduce((a, b) => a + b);
  return shares.map((share) => share / total);
}
