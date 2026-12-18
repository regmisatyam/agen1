'use strict';
const tabs = document.getElementById('tabs');
const address = document.getElementById('address');

const button = (text, className, label, action) => {
  const el = document.createElement('button');
  el.type = 'button';
  el.className = className;
  el.textContent = text;
  el.setAttribute('aria-label', label);
  el.addEventListener('click', action);
  return el;
};

window.browser.onState((state) => {
  tabs.replaceChildren(...state.tabs.map((tab) => {
    const box = document.createElement('div');
    box.className = `tab${tab.current ? ' current' : ''}${tab.agent ? ' agent' : ''}`;
    const name = button(tab.title, 'name', `${tab.agent ? `${tab.name}: ` : ''}${tab.title}`, () => window.browser.do('select', tab.name));
    name.dataset.agent = tab.name;
    name.setAttribute('role', 'tab');
    name.setAttribute('aria-selected', String(tab.current));
    box.append(name, button('×', 'close', `Close ${tab.title}`, () => window.browser.do('close', tab.name)));
    return box;
  }));
  const add = button('+', '', 'New tab', () => { window.browser.do('new'); address.focus(); });
  add.id = 'new';
  tabs.append(add);
  if (document.activeElement !== address) address.value = state.url;
  document.querySelector('[data-do=back]').disabled = !state.back || state.agent;
  document.querySelector('[data-do=forward]').disabled = !state.forward || state.agent;
  document.querySelector('[data-do=reload]').disabled = !state.url || state.agent;
  document.getElementById('who').textContent = state.agent ? 'An agent is using this tab' : state.loading ? 'Loading' : '';
});

for (const el of document.querySelectorAll('[data-do]')) el.addEventListener('click', () => window.browser.do(el.dataset.do));
address.addEventListener('focus', () => address.select());
document.getElementById('go').addEventListener('submit', (event) => {
  event.preventDefault();
  if (address.value.trim()) window.browser.do('go', address.value);
  address.blur();
});
