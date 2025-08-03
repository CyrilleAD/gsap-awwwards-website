import { useGSAP } from "@gsap/react";
import gsap from "gsap";
import { SplitText } from "gsap/all";
import { useMediaQuery } from "react-responsive";
import { useTranslation } from "../hooks/useTranslation";
import { useLanguage } from "../contexts/LanguageContext";
import { useEffect, useRef } from "react";

const HeroSection = () => {
  const { t } = useTranslation();
  const { language } = useLanguage();
  const titleRef = useRef();
  const subtitleRef = useRef();
  const isMobile = useMediaQuery({
    query: "(max-width: 768px)",
  });

  const isTablet = useMediaQuery({
    query: "(max-width: 1024px)",
  });

  useGSAP(() => {
    const titleSplit = SplitText.create(".hero-title", {
      type: "chars",
    });

    const tl = gsap.timeline({
      delay: 1,
    });

    tl.to(".hero-content", {
      opacity: 1,
      y: 0,
      ease: "power1.inOut",
    })
      .to(
        ".hero-text-scroll",
        {
          duration: 1,
          clipPath: "polygon(0% 0%, 100% 0%, 100% 100%, 0% 100%)",
          ease: "circ.out",
        },
        "-=0.5"
      )
      .from(
        titleSplit.chars,
        {
          yPercent: 200,
          stagger: 0.02,
          ease: "power2.out",
        },
        "-=0.5"
      );

    const heroTl = gsap.timeline({
      scrollTrigger: {
        trigger: ".hero-container",
        start: "1% top",
        end: "bottom top",
        scrub: true,
      },
    });
    heroTl.to(".hero-container", {
      rotate: 7,
      scale: 0.9,
      yPercent: 30,
      ease: "power1.inOut",
    });
  });

  useEffect(() => {
    if (titleRef.current && subtitleRef.current) {
      const tl = gsap.timeline();
      
      // Animation d'échange entre titre et sous-titre
      tl.to([titleRef.current, subtitleRef.current], {
        y: (index) => index === 0 ? -100 : 100, // titre monte, sous-titre descend
        opacity: 0,
        duration: 0.4,
        ease: "power2.in"
      })
      .set([titleRef.current, subtitleRef.current], {
        y: (index) => index === 0 ? 100 : -100 // repositionnement inverse
      })
      .to([titleRef.current, subtitleRef.current], {
        y: 0,
        opacity: 1,
        duration: 0.6,
        ease: "back.out(1.7)"
      });
    }
  }, [language]);

  return (
    <section className="bg-main-bg">
      <div className="hero-container">
        {isTablet ? (
          <>
            {isMobile && (
              <img
                src="/images/hero-bg.png"
                className="absolute bottom-40 size-full object-cover"
              />
            )}
            <img
              src="/images/hero-img.png"
              className="absolute bottom-0 left-1/2 -translate-x-1/2 object-auto"
            />
          </>
        ) : (
          <video
            src="/videos/hero-bg.mp4"
            autoPlay
            muted
            playsInline
            className="absolute inset-0 w-full h-full object-cover"
          />
        )}
        <div className="hero-content opacity-0">
          <div className="overflow-hidden">
            <h1 className="hero-title" ref={titleRef}>{t('hero.title')}</h1>
          </div>
          <div
            style={{
              clipPath: "polygon(50% 0, 50% 0, 50% 100%, 50% 100%)",
            }}
            className="hero-text-scroll"
          >
            <div className="hero-subtitle" ref={subtitleRef}>
              <h1>{t('hero.subtitle')}</h1>
            </div>
          </div>

          <h2>
            {t('hero.description')}
          </h2>

          <div className="hero-button">
            <p>{t('hero.button')}</p>
          </div>
        </div>
      </div>
    </section>
  );
};

export default HeroSection;
