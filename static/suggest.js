/*
 * Search-bar suggestions. Any <input data-suggest="/api/suggest"> inside a form gets a list of
 * conditions, medicines and spelling fixes while the user types. Picking one searches for it.
 * Keys: Up/Down to move, Enter to search, Esc to close.
 */
(function () {
    'use strict';

    var ICONS = { condition: 'fa-heartbeat', medicine: 'fa-pills', term: 'fa-search', correction: 'fa-spell-check' };
    var KINDS = { condition: 'Condition', medicine: 'Medicine', term: 'Word', correction: 'Search' };
    var DELAY_MS = 150;

    // Wrap the part of `text` that matches what was typed in <mark>, without using innerHTML.
    function fillText(el, text, typed) {
        var lower = text.toLowerCase();
        var q = typed.toLowerCase();
        var at = lower.indexOf(q) === 0 ? 0 : lower.indexOf(' ' + q);
        if (at > 0) at += 1;
        if (!q || at < 0) {
            el.textContent = text;
            return;
        }
        var mark = document.createElement('mark');
        mark.textContent = text.slice(at, at + q.length);
        el.append(text.slice(0, at), mark, text.slice(at + q.length));
    }

    function setup(input) {
        var form = input.form;
        if (!form) return;
        var listId = 'suggest-' + Math.random().toString(36).slice(2, 9);
        var list = document.createElement('ul');
        list.id = listId;
        list.className = 'suggest-list';
        list.setAttribute('role', 'listbox');
        list.setAttribute('aria-label', 'Search suggestions');
        list.hidden = true;
        form.classList.add('suggest-host');
        form.appendChild(list);

        input.setAttribute('role', 'combobox');
        input.setAttribute('aria-autocomplete', 'list');
        input.setAttribute('aria-expanded', 'false');
        input.setAttribute('aria-controls', listId);
        input.setAttribute('autocomplete', 'off');

        var options = [];     // {el, item}
        var active = -1;
        var typed = input.value;
        var timer = null;
        var pending = null;

        function close() {
            list.hidden = true;
            input.setAttribute('aria-expanded', 'false');
            input.removeAttribute('aria-activedescendant');
            active = -1;
        }

        function place() {
            list.style.top = (input.offsetTop + input.offsetHeight + 6) + 'px';
            list.style.left = input.offsetLeft + 'px';
            list.style.width = input.offsetWidth + 'px';
        }

        function highlight(index) {
            options.forEach(function (o, i) {
                o.el.classList.toggle('is-active', i === index);
                o.el.setAttribute('aria-selected', i === index ? 'true' : 'false');
            });
            active = index;
            if (index < 0) {
                input.removeAttribute('aria-activedescendant');
                input.value = typed;
            } else {
                input.setAttribute('aria-activedescendant', options[index].el.id);
                input.value = options[index].item.text;
                options[index].el.scrollIntoView({ block: 'nearest' });
            }
        }

        function choose(index) {
            input.value = options[index].item.text;
            close();
            if (form.requestSubmit) form.requestSubmit();   // fires the page's submit handlers
            else form.submit();
        }

        function render(data, query) {
            list.replaceChildren();
            options = [];
            active = -1;
            var items = (data && data.suggestions) || [];
            if (!items.length) {
                close();
                return;
            }
            if (items[0].corrected && data.corrected) {
                var note = document.createElement('li');
                note.className = 'suggest-note';
                note.setAttribute('role', 'presentation');
                var fix = document.createElement('strong');
                fix.textContent = data.corrected;
                note.append('Did you mean ', fix, '?');
                list.appendChild(note);
            }
            items.forEach(function (item, i) {
                if (i > 0 && items[i - 1].corrected && !item.corrected) {
                    var sep = document.createElement('li');
                    sep.className = 'suggest-sep';
                    sep.setAttribute('role', 'presentation');
                    list.appendChild(sep);
                }
                var li = document.createElement('li');
                li.id = listId + '-' + i;
                li.className = 'suggest-item' + (item.corrected ? ' is-fix' : '');
                li.setAttribute('role', 'option');
                li.setAttribute('aria-selected', 'false');

                var icon = document.createElement('i');
                icon.className = 'fas ' + (ICONS[item.kind] || 'fa-search');
                icon.setAttribute('aria-hidden', 'true');
                var text = document.createElement('span');
                text.className = 'suggest-text' + (item.kind === 'medicine' ? ' is-name' : '');
                fillText(text, item.text, item.corrected ? data.corrected : query);
                var kind = document.createElement('span');
                kind.className = 'suggest-kind';
                kind.textContent = KINDS[item.kind] || '';

                li.append(icon, text, kind);
                li.addEventListener('mousedown', function (e) { e.preventDefault(); });  // keep focus in the box
                li.addEventListener('click', function () { choose(i); });
                list.appendChild(li);
                options.push({ el: li, item: item });
            });
            place();
            list.hidden = false;
            input.setAttribute('aria-expanded', 'true');
        }

        function load() {
            var query = input.value.trim();
            if (query.length < 2) {
                close();
                return;
            }
            if (pending) pending.abort();
            pending = new AbortController();
            fetch(input.dataset.suggest + '?q=' + encodeURIComponent(query), {
                signal: pending.signal,
                credentials: 'same-origin',
                headers: { Accept: 'application/json' }
            })
                .then(function (r) { return r.ok ? r.json() : null; })
                .then(function (data) {
                    // Drop answers to text that has changed since, or when the user has left the box.
                    if (input.value.trim() === query && document.activeElement === input) render(data, query);
                })
                .catch(function () { /* aborted or offline: keep typing as normal */ });
        }

        input.addEventListener('input', function () {
            typed = input.value;
            clearTimeout(timer);
            timer = setTimeout(load, DELAY_MS);
        });

        input.addEventListener('focus', function () {
            if (input.value.trim().length >= 2) {
                typed = input.value;
                load();
            }
        });

        input.addEventListener('keydown', function (e) {
            if (list.hidden || !options.length) return;
            if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                e.preventDefault();
                var n = options.length + 1;   // one extra stop: back to what was typed
                var step = e.key === 'ArrowDown' ? 1 : -1;
                highlight(((active + 1 + step + n) % n) - 1);
            } else if (e.key === 'Enter' && active >= 0) {
                e.preventDefault();
                choose(active);
            } else if (e.key === 'Escape') {
                e.preventDefault();
                if (active >= 0) highlight(-1);
                close();
            }
        });

        input.addEventListener('blur', close);
        form.addEventListener('submit', function () {
            clearTimeout(timer);
            if (pending) pending.abort();
            close();
        });
        window.addEventListener('resize', function () { if (!list.hidden) place(); });
    }

    function init() {
        document.querySelectorAll('input[data-suggest]').forEach(setup);
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
