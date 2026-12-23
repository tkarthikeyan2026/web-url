export default function FeatureCard({ icon, title, description, tone }) {
  return (
    <article className="feature-card">
      <div className={`feature-icon ${tone}`} aria-hidden="true">
        {icon}
      </div>
      <h3>{title}</h3>
      <p>{description}</p>
    </article>
  );
}
