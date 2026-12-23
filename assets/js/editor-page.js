"use strict";

// Code sent here by "open in editor" in a chapter (code-boxes.js) becomes a
// file of the interactive editor. webppl-homepage.js calls this after it has
// set up its files and before it draws them.

window.addSentFile = function () {
  var sent = localStorage.getItem("agentmodels:open-in-editor");
  if (!sent) return;
  localStorage.removeItem("agentmodels:open-in-editor");
  sent = JSON.parse(sent);
  var state = JSON.parse(localStorage.WebPPLEditorState);
  // A file with this name and code is already there: show it again.
  var ids = Object.keys(state.files);
  var id = ids.find(function (key) {
    var blocks = Object.values(state.files[key].blocks);
    return state.files[key].name === sent.name && blocks.length === 1 && blocks[0].content === sent.code;
  });
  if (id === undefined) {
    id = String(Math.max.apply(null, ids.map(Number)) + 1);
    state.files[id] = {name: sent.name, blocks: {1: {type: "code", content: sent.code, orderingKey: 1}}};
  }
  state.selectedFile = id;
  localStorage.WebPPLEditorState = JSON.stringify(state);
};
