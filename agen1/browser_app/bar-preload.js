'use strict';
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('browser', {
  do: (action, value) => ipcRenderer.send('do', String(action), value === undefined ? '' : String(value)),
  onState: (show) => ipcRenderer.on('state', (_event, state) => show(state)),
});
