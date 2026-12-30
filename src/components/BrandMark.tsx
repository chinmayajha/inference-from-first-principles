import React from 'react';

/** A chip outline with its pin-1 corner cut, holding a roofline. Also used as the favicon. */
export const BrandMark: React.FC<{ size?: number }> = ({ size = 30 }) => (
  <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <path
      d="M10 1v4M16 1v4M22 1v4M10 27v4M16 27v4M22 27v4M1 10h4M1 16h4M1 22h4M27 10h4M27 16h4M27 22h4"
      stroke="var(--gold)"
      strokeWidth="2"
    />
    <path d="M9.5 5H27v22H5V9.5z" fill="var(--gold)" />
    <path
      d="m9 22.5 8.5-10H23"
      stroke="var(--gold-ink)"
      strokeWidth="2.6"
      strokeLinecap="square"
    />
  </svg>
);
