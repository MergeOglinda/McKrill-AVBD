const NARROW = 760;

export function titleCard(storageKey: string): void {
  const card = document.querySelector<HTMLDivElement>('#card');
  const toggle = document.querySelector<HTMLButtonElement>('#card-toggle');
  const head = document.querySelector<HTMLElement>('#card-head');
  if (!card || !toggle || !head) return;
  const set = (collapsed: boolean) => {
    card.classList.toggle('collapsed', collapsed);
    toggle.textContent = collapsed ? '+' : '–';
    toggle.title = collapsed ? 'About this demo' : 'Hide';
    toggle.setAttribute('aria-label', collapsed ? 'Show about this demo' : 'Hide about this demo');
    toggle.setAttribute('aria-expanded', String(!collapsed));
  };
  try {
    set(localStorage.getItem(storageKey) === '1' || window.innerWidth < NARROW);
  } catch {
    set(window.innerWidth < NARROW);
  }
  head.onclick = () => {
    const collapsed = !card.classList.contains('collapsed');
    set(collapsed);
    try {
      localStorage.setItem(storageKey, collapsed ? '1' : '0');
    } catch {
    }
  };
}
