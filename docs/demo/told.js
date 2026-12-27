/* The film with the voice: one large button until it runs. The link at the top of the page starts it, too. */
const box = document.querySelector(".told");
const film = box.querySelector("video");
const start = () => film.play().catch(() => (film.controls = true));
film.controls = false; // until it runs, there is only the button
box.querySelector("button").onclick = start;
document.querySelector(".watch").addEventListener("click", start);
film.addEventListener("play", () => {
  film.controls = true;
  box.classList.add("is-on");
});
