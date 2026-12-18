// Which addresses agents may open: public web pages only. A page must not be able to send an
// agent to the user's own computer, router, or intranet.
'use strict';

const PRIVATE_SUFFIXES = ['.localhost', '.local', '.internal', '.intranet', '.lan', '.home', '.corp', '.home.arpa'];

function privateIPv4(address) {
  const part = address.split('.').map(Number);
  if (part.length !== 4 || part.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) return false;
  const [a, b] = part;
  return a === 0 || a === 10 || a === 127 || a >= 224 || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31)
    || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127) || (a === 198 && (b === 18 || b === 19)) || (a === 192 && b === 0 && part[2] === 0);
}

function privateAddress(address) {
  const ip = address.toLowerCase().replace(/^\[|\]$/g, '').split('%')[0];
  if (!ip.includes(':')) return privateIPv4(ip);
  if (ip === '::' || ip === '::1' || /^f[cd]/.test(ip) || /^fe[89ab]/.test(ip) || /^ff/.test(ip)) return true;
  // An IPv4 address inside an IPv6 one: ::ffff:127.0.0.1, or ::ffff:7f00:1 as URLs write it.
  const dotted = ip.match(/:(\d+\.\d+\.\d+\.\d+)$/);
  if (dotted) return privateIPv4(dotted[1]);
  const mapped = ip.match(/^(?:::ffff:|64:ff9b::)([0-9a-f]{1,4}):([0-9a-f]{1,4})$/);
  if (!mapped) return false;
  const [high, low] = [parseInt(mapped[1], 16), parseInt(mapped[2], 16)];
  return privateIPv4([high >> 8, high & 255, low >> 8, low & 255].join('.'));
}

function privateHost(hostname) {
  const host = hostname.toLowerCase().replace(/\.$/, '');
  if (host.startsWith('[') || /^\d+\.\d+\.\d+\.\d+$/.test(host)) return privateAddress(host);
  return !host.includes('.') || PRIVATE_SUFFIXES.some((suffix) => host.endsWith(suffix));
}

module.exports = { privateAddress, privateHost };
