import { useId } from "react";
import { isPersonaId, personaLabel, type PersonaId } from "../api/personas";

export interface PersonaAvatarProps {
  persona: string;
  size?: number;
  title?: string;
  decorative?: boolean;
  speaking?: boolean;
  className?: string;
}

const CIRCLE_FILL: Record<PersonaId, string> = {
  neutral: "#dfe6ec",
  strict: "#ecdcd7",
  encouraging: "#fbe6cf",
};

const FALLBACK_FILL = "#dfe6ec";

function NeutralFace({ detailed }: { detailed: boolean }) {
  if (!detailed) {
    return (
      <>
        <circle cx="50" cy="42" r="19" fill="#f1cfb4" />
        <path
          d="M30 40c0-16 12-24 22-24 12 0 20 8 20 22-6-8-14-10-24-9-8 1-14 5-18 11z"
          fill="#3e3a36"
        />
        <path d="M18 100c0-22 14-34 32-34s32 12 32 34z" fill="#5f7487" />
      </>
    );
  }
  return (
    <>
      <path d="M18 100c0-22 14-34 32-34s32 12 32 34z" fill="#5f7487" />
      <circle cx="50" cy="42" r="19" fill="#f1cfb4" />
      <path
        d="M30 40c0-16 12-24 22-24 12 0 20 8 20 22-6-8-14-10-24-9-8 1-14 5-18 11z"
        fill="#3e3a36"
      />
      <circle cx="43" cy="44" r="2.4" fill="#2b2926" />
      <circle cx="57" cy="44" r="2.4" fill="#2b2926" />
      <path
        d="M44 54h12"
        stroke="#a86a4e"
        strokeWidth="2.6"
        strokeLinecap="round"
      />
    </>
  );
}

function StrictFace({ detailed }: { detailed: boolean }) {
  if (!detailed) {
    return (
      <>
        <circle cx="50" cy="42" r="19" fill="#d9a98a" />
        <path
          d="M31 36c2-14 12-20 20-20 10 0 18 6 19 20-6-6-12-8-20-8s-14 2-19 8z"
          fill="#1f1d1b"
        />
        <path d="M16 100c0-24 15-36 34-36s34 12 34 36z" fill="#3a3c44" />
      </>
    );
  }
  return (
    <>
      <path d="M16 100c0-24 15-36 34-36s34 12 34 36z" fill="#3a3c44" />
      <path d="M42 66l8 14 8-14z" fill="#fff" />
      <circle cx="50" cy="42" r="19" fill="#d9a98a" />
      <path
        d="M31 36c2-14 12-20 20-20 10 0 18 6 19 20-6-6-12-8-20-8s-14 2-19 8z"
        fill="#1f1d1b"
      />
      <path
        d="M38 38l9 3M62 38l-9 3"
        stroke="#1f1d1b"
        strokeWidth="3"
        strokeLinecap="round"
      />
      <circle cx="43" cy="45" r="2.3" fill="#1f1d1b" />
      <circle cx="57" cy="45" r="2.3" fill="#1f1d1b" />
      <path
        d="M43 55h14"
        stroke="#7a4a36"
        strokeWidth="2.8"
        strokeLinecap="round"
      />
    </>
  );
}

function EncouragingFace({ detailed }: { detailed: boolean }) {
  if (!detailed) {
    return (
      <>
        <path
          d="M26 50c-4-26 10-38 24-38s28 12 24 38c-1 10-3 18-6 24H32c-3-6-5-14-6-24z"
          fill="#6b3f26"
        />
        <circle cx="50" cy="44" r="19" fill="#f1cfb4" />
        <path
          d="M31 40c2-12 10-20 20-20 12 0 19 8 19 20-6-6-12-8-20-8s-14 2-19 8z"
          fill="#6b3f26"
        />
        <path
          d="M42 53q8 9 16 0"
          fill="none"
          stroke="#a8523a"
          strokeWidth="3.5"
          strokeLinecap="round"
        />
      </>
    );
  }
  return (
    <>
      <path d="M16 100c0-24 15-36 34-36s34 12 34 36z" fill="#e0893d" />
      <path
        d="M26 50c-4-26 10-38 24-38s28 12 24 38c-1 10-3 18-6 24H32c-3-6-5-14-6-24z"
        fill="#6b3f26"
      />
      <circle cx="50" cy="44" r="19" fill="#f1cfb4" />
      <path
        d="M31 40c2-12 10-20 20-20 12 0 19 8 19 20-6-6-12-8-20-8s-14 2-19 8z"
        fill="#6b3f26"
      />
      <path
        d="M42 44q3-4 6 0M52 44q3-4 6 0"
        fill="none"
        stroke="#2b2926"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
      <path
        d="M42 53q8 9 16 0"
        fill="none"
        stroke="#a8523a"
        strokeWidth="2.8"
        strokeLinecap="round"
      />
      <circle cx="38" cy="52" r="3.5" fill="#f0a98f" opacity=".6" />
      <circle cx="62" cy="52" r="3.5" fill="#f0a98f" opacity=".6" />
    </>
  );
}

function FaceArtwork({ persona, detailed }: { persona: string; detailed: boolean }) {
  if (persona === "neutral") return <NeutralFace detailed={detailed} />;
  if (persona === "strict") return <StrictFace detailed={detailed} />;
  if (persona === "encouraging") return <EncouragingFace detailed={detailed} />;
  return null;
}

export function PersonaAvatar({
  persona,
  size = 40,
  title,
  decorative = false,
  speaking = false,
  className,
}: PersonaAvatarProps) {
  const clipId = `va-avatar-clip-${useId()}`;
  const known = isPersonaId(persona);
  const circleFill = known ? CIRCLE_FILL[persona] : FALLBACK_FILL;
  const detailed = size >= 64;
  const accessibleName = title ?? personaLabel(persona) ?? "Persona";
  const classes = [
    "persona-avatar",
    speaking ? "persona-avatar-speaking" : "",
    className ?? "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <svg
      viewBox="0 0 100 100"
      width={size}
      height={size}
      className={classes}
      data-persona={known ? persona : "unknown"}
      data-speaking={speaking ? "true" : undefined}
      role={decorative ? undefined : "img"}
      aria-label={decorative ? undefined : accessibleName}
      aria-hidden={decorative ? "true" : undefined}
      focusable="false"
    >
      {!decorative && title && <title>{title}</title>}
      <defs>
        <clipPath id={clipId}>
          <circle cx="50" cy="50" r="44" />
        </clipPath>
      </defs>
      <circle cx="50" cy="50" r="44" fill={circleFill} />
      <g clipPath={`url(#${clipId})`}>
        <FaceArtwork persona={persona} detailed={detailed} />
      </g>
      <circle
        cx="50"
        cy="50"
        r="44"
        fill="none"
        stroke="rgba(0, 0, 0, 0.12)"
        strokeWidth="1.5"
      />
    </svg>
  );
}
